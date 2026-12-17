"""FARI one-step inversion on the original GS and Tree-Ring study releases."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from experiments.sd21.assets import file_hash
from pilotbind.images import offline_gpu

from . import sembind

CARRIERS = {"fari_gs": "gs", "fari_tr": "tr"}
METHODS = tuple(CARRIERS)
DIGEST = "6e5f16627c26d13ed13850db57a65875f1c5d5eb73fc319c0b0d9b29ebc67f79"


def classify(method, row, point=None):
    return sembind.classify(CARRIERS[method], row, point)


def calibrate(method, rows):
    return sembind.calibrate(CARRIERS[method], rows)


def weights(path):
    if file_hash(path) != {"bytes": 10299221, "sha256": DIGEST}:
        raise ValueError("Unrecognized FARI weights")


def branch(torch, down, up):
    def add(module, args, result):
        project = torch.nn.functional.linear
        return result + project(project(args[0], down), up)

    return add


def attach(torch, model, params, expected=144):
    """Add rank-8 residuals to a verification-only model, keeping the generator intact."""
    suffix = ".lora_layer.lora_down.weight"
    names = sorted(k[: -len(suffix)] for k in params if k.endswith(suffix))
    if len(names) != expected or len(params) != 2 * expected:
        raise ValueError("Incomplete FARI adapter")
    pending = []
    for name in names:
        layer = model.get_submodule(name)
        if not isinstance(layer, torch.nn.Linear):
            raise TypeError("Expected an attention or projection layer")
        down = params[name + suffix]
        up = params[name + ".lora_layer.lora_up.weight"]
        if (
            down.shape != (8, layer.in_features)
            or up.shape != (layer.out_features, 8)
            or not torch.isfinite(down).all()
            or not torch.isfinite(up).all()
        ):
            raise ValueError("Incompatible projection dimensions or values")
        pending.append((layer, branch(torch, down.to(layer.weight), up.to(layer.weight))))
    for layer, hook in pending:
        layer.register_forward_hook(hook)


def endpoint(x, prediction, alpha):
    if not 0 < alpha < 1 or prediction.shape != x.shape:
        raise ValueError("Bad one-step prediction")
    return alpha**0.5 * x + (1.0 - alpha) ** 0.5 * prediction


class Reader:
    def __init__(self, backend):
        torch = offline_gpu()
        from diffusers import UNet2DConditionModel

        path = Path(os.environ["PILOTBIND_FARI"])
        weights(path)
        self.torch = torch
        self.net = (
            UNet2DConditionModel.from_pretrained(
                str(backend.assets.sd21),
                subfolder="unet",
                local_files_only=True,
                use_safetensors=True,
                torch_dtype=torch.float32,
            )
            .eval()
            .requires_grad_(False)
        )
        params = torch.load(path, map_location="cpu", weights_only=True)
        self.net.to("cuda")
        attach(torch, self.net, params)
        with torch.inference_mode():
            empty, _ = backend.pipe.encode_prompt([""], "cuda", 1, False)
            self.empty = empty.float()
        self.alpha = float(backend.pipe.scheduler.alphas_cumprod[-1])

    def __call__(self, traces):
        torch = self.torch
        with torch.inference_mode():
            x = torch.as_tensor(np.stack([p[0] for p in traces]), device="cuda", dtype=torch.float32)
            pred = self.net(
                x,
                0,
                encoder_hidden_states=self.empty.expand(len(traces), -1, -1),
                return_dict=False,
            )[0]
            latents = endpoint(x, pred, self.alpha).cpu().numpy()
        if not np.isfinite(latents).all():
            raise ValueError("Non-finite FARI endpoint")
        return [{50: z} for z in latents]


class Adapter:
    def __init__(self, method, backend):
        self.reader = Reader(backend)
        self.carrier = sembind.Adapter(CARRIERS[method], backend)

    def score(self, images, traces, keys):
        if not images or not len(images) == len(traces) == len(keys):
            raise ValueError("Unpaired one-step comparisons")
        return self.carrier.score(images, self.reader(traces), keys)
