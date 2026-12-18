"""Pinned RGB feature extractors for the designated Linux research server."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np

from experiments.sd21.protocol import digest

FID_FILE = "weights-inception-2015-12-05-6726825d.pth"
FID_SHA = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
CLIP_SHA = {
    "model.safetensors": "384d67c1233d709ed1901bfca2ca1ed014f7cb5740e84a7bc4b964b42c131b08",
    "config.json": "6c4264ba545a6e70ef78dfda24d975e7035dc2481387da603b3f2e53c36bad47",
    "merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    "preprocessor_config.json": "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
    "special_tokens_map.json": "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf",
    "tokenizer.json": "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
    "tokenizer_config.json": "e19f34ef773563fb695f96cfcae1e4c7b112ab6ad532f6962061df5242d924f0",
    "vocab.json": "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
}
REVISION = "4b0305adc6802b2632e11cbe6606a9bdd43d35c9"


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4194304), b""):
            h.update(block)
    return h.hexdigest()


def server():
    if os.environ.get("PILOTBIND_REMOTE") != "1" or sys.platform != "linux":
        raise RuntimeError("Feature extraction is restricted to the research server")


def prepare(cpu):
    server()
    if cpu:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise ValueError("CPU extraction requires an explicitly empty GPU selection")
        import torch
    else:
        from pilotbind.images import offline_gpu

        torch = offline_gpu()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch, "cpu" if cpu else "cuda"


def source_tag():
    return digest(
        {
            "inception": FID_SHA,
            "clip": CLIP_SHA,
            "revision": REVISION,
            "code": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        }
    )


class Inception:
    """torch-fidelity TensorFlow-compatible pool3 on original decoded pixels."""

    def __init__(self, root, cpu=True):
        self.torch, self.device = prepare(cpu)
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

        p = root / "assets" / FID_FILE
        if checksum(p) != FID_SHA:
            raise ValueError("Unrecognized Inception weights")
        self.net = (
            FeatureExtractorInceptionV3(
                "inception-v3-compat", ["2048"], feature_extractor_weights_path=str(p)
            )
            .eval()
            .to(self.device)
        )

    def __call__(self, images):
        if not images or any(i.mode != "RGB" for i in images):
            raise ValueError("Expected RGB")
        # Original COCO photos vary in size. The extractor performs its own TF1.x resize.
        if len({i.size for i in images}) > 1:
            return np.concatenate([self([im]) for im in images])
        x = (
            self.torch.from_numpy(np.stack([np.asarray(i) for i in images]))
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        with self.torch.inference_mode():
            y = self.net(x.to(self.device))[0].cpu().numpy()
        if y.shape != (len(images), 2048) or not np.isfinite(y).all():
            raise ValueError("Invalid Inception features")
        return y


class TextImage:
    """LAION ViT-g/14 trained with OpenCLIP, HF conversion. No logit scaling."""

    def __init__(self, root, cpu=False):
        self.torch, self.device = prepare(cpu)
        from transformers import CLIPModel, CLIPProcessor

        p = root / "assets/clip-g"
        if any(checksum(p / k) != v for k, v in CLIP_SHA.items()):
            raise ValueError("Unrecognized ViT-g/14 assets")
        self.prep = CLIPProcessor.from_pretrained(p, local_files_only=True)
        model, info = CLIPModel.from_pretrained(
            p,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=self.torch.float32,
            output_loading_info=True,
        )
        invalid = [
            x
            for k in ("missing_keys", "unexpected_keys", "mismatched_keys")
            for x in info[k]
            if not str(x).endswith("position_ids")
        ]
        if invalid or info["error_msgs"]:
            raise ValueError(f"Unmatched CLIP weights {invalid}")
        if model.config.vision_config.num_hidden_layers != 40 or model.config.projection_dim != 1024:
            raise ValueError("Wrong CLIP variant")
        self.net = model.eval().to(self.device)

    def embed(self, *, images=None, text=None):
        if (images is None) == (text is None):
            raise ValueError("Supply exactly one modality")
        with self.torch.inference_mode():
            if text is not None:
                batch = self.prep(text=text, padding=True, truncation=False, return_tensors="pt")
                if batch.input_ids.shape[1] > 77:
                    raise ValueError("Excessive text length")
                vectors = self.net.get_text_features(**batch.to(self.device))
            else:
                batch = self.prep(images=images, return_tensors="pt")
                vectors = self.net.get_image_features(**batch.to(self.device))
            values = self.torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()
        if values.shape != (len(images if images is not None else text), 1024) or not np.allclose(
            np.linalg.norm(values, axis=1), 1, rtol=1e-5
        ):
            raise ValueError("Invalid ViT-g feature")
        return values

    def __call__(self, images, text):
        if len(images) != len(text):
            raise ValueError("Mismatched text batch")
        return np.sum(self.embed(images=images) * self.embed(text=text), axis=1)
