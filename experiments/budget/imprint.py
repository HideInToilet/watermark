"""Paired RGB-only Imprint-F study with the public CVPR 2025 implementation."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.frontier.controls import natural, pixel_digest
from experiments.frontier.recover import save
from experiments.frontier.suite import load
from experiments.sd21.protocol import digest, hash_bytes
from pilotbind.images import Assets, offline_gpu

from . import engine, panel
from .protocol import CANDIDATE, arm, lock, protocol

# and-mill/semantic-forgery, public Imprint-F, without an optional cover mask.
REVISION = "ca68950cd7b53b8438a49580f134b2a0db28d778"
EMPTY = hash_bytes(b"")
UPSTREAM = {
    "run_imprint_forgery.py": "636dd0cb86f8b5d494e2b5213a9fdcf5001b1f4ba9705caae89ca14e9d71d12f",
    "utils/imprint_utils.py": "1c95450d48462cac0b1a631e97f83f5abeafd73452de9e46919a403d0641830b",
    "utils/image_utils.py": "99095d47638908c6b104797ea5bd99e41d57e98dbe00f77861f5e20b74f2d628",
    "utils/wm/wm_provider.py": "b35b20cf63a0b6a39d443d8539bf40c7e0bfc079a5205f0dcf013b4534ceb93a",
    "utils/__init__.py": EMPTY,
    "utils/wm/__init__.py": EMPTY,
}
METHODS = ("tripwire_gspp", CANDIDATE)
STARTS = (0, 20, 40, 60)
STEPS = 50
LR = 0.01


def indices(first):
    if first not in STARTS:
        raise ValueError("Unregistered Imprint group")
    return [(i, i // 20 + 25 * (i % 20)) for i in range(first, first + 4)]


def plan():
    return {
        "protocol": digest(protocol()),
        "source": REVISION,
        "upstream": UPSTREAM,
        "module": engine.fingerprint_files([Path(__file__)]),
        "methods": list(METHODS),
        "positions": [list(pair) for first in STARTS for pair in indices(first)],
        "observation": "Released RGB and a paired natural cover only",
        "attacker": "SD 2.1 Base, empty prompt, DDIM inversion, FP32",
        "inversion_steps": 50,
        "updates": STEPS,
        "adam_lr": LR,
        "endpoint": "One final RGB result per pair, no detection feedback or retries",
    }


def dependencies(work):
    folder = work / "public_cvpr25"
    for name, expected in UPSTREAM.items():
        f = folder / name
        if f.resolve() != folder.resolve() / name or hash_bytes(f.read_bytes()) != expected:
            raise ValueError("Unrecognized official source file")
    return folder


def official(work):
    path = dependencies(work)
    sys.path.insert(0, str(path))
    try:
        from utils import imprint_utils as module

        if Path(module.__file__).resolve() != path.resolve() / "utils/imprint_utils.py":
            raise ValueError("Unexpected provider path")
        return module
    finally:
        sys.path.pop(0)


def material(work, method, first):
    """Load the RGB arrays only. Never hand the solver a key, latent, trace or decision."""
    if method not in METHODS:
        raise ValueError("Unknown issuer")
    locations = indices(first)
    signature = arm(method)[0]
    release = engine.pixels(work / "test", method, first, signature) / "clean.npz"
    with np.load(release, allow_pickle=False) as f:
        originals = [Image.fromarray(x) for x in f["images"]]
        if str(f["signature"]) != signature or f["pixels"].tolist() != pixel_digest(originals):
            raise ValueError("Unregistered public image")
    negatives = panel.read(work, "negative")
    photos = Path(os.environ["PILOTBIND_NULL_IMAGES"])
    covers = []
    for _, j in locations:
        if negatives[j]["dataset"] != "natural":
            raise ValueError("Expected a natural cover")
        covers.append(natural(photos, negatives[j]))
    inputs = {
        "plan": digest(plan()),
        "method": method,
        "first": first,
        "signature": signature,
        "source": pixel_digest(originals),
        "cover": pixel_digest(covers),
    }
    if len(originals) != 4 or len(set(inputs["source"] + inputs["cover"])) != 8:
        raise ValueError("Missing or duplicated RGB material")
    return originals, covers, inputs


def result_file(work, method, first):
    return work / "imprint" / "queries" / method / f"{first:04d}.npz"


def quality(originals, outputs):
    from skimage.metrics import structural_similarity

    values = []
    for src, out in zip(originals, outputs, strict=True):
        a, b = np.asarray(src, dtype=float), np.asarray(out, dtype=float)
        mse = float(np.mean((a - b) ** 2))
        if mse <= 0 or not math.isfinite(mse):
            raise ValueError("Expected a measurable cover change")
        values.append(
            {
                "psnr": 10 * math.log10(255**2 / mse),
                "ssim": float(structural_similarity(a, b, channel_axis=-1, data_range=255)),
            }
        )
    return values


def restored(file, inputs):
    with np.load(file, allow_pickle=False) as f:
        images = [Image.fromarray(x) for x in f["images"]]
        if (
            str(f["inputs"]) != digest(inputs)
            or len(images) != 4
            or f["pixels"].tolist() != pixel_digest(images)
            or int(f["steps"]) != STEPS
            or not float(f["time"]) > 0
        ):
            raise ValueError("Changed public Imprint result")
        return images, float(f["time"])


class PublishedImprint:
    """Use the authors' differentiable SD pipeline, batching independent per-cover losses."""

    def __init__(self, work):
        self.torch = offline_gpu()
        self.lib = official(work)
        self.pipe, _, self.scheduler = self.lib.load_attacker_pipe(
            modelid=str(Assets.from_env(instance_only=True).sd21), scheduler="DDIM", device="cuda"
        )
        self.diff = self.lib.DiffPipe(self.pipe, scheduler=self.scheduler, device=self.pipe.device)
        self.pipe.vae.requires_grad_(False)
        self.pipe.text_encoder.requires_grad_(False)
        with self.torch.no_grad():
            self.empty = self.pipe.encode_prompt("", self.pipe.device, 1, True, "")[0].detach()

    def generate(self, references, covers):
        torch = self.torch
        if not 1 <= len(references) == len(covers) <= 4:
            raise ValueError("Unequal public references and covers")
        with torch.no_grad():
            targets = torch.cat(
                [
                    self.lib.invert_image(
                        pipe=self.pipe,
                        image=im,
                        scheduler=self.scheduler,
                        num_inference_steps=50,
                        guidance_scale=1.0,
                        resolution=512,
                    )
                    for im in references
                ]
            )
            start = torch.cat([self.lib.pixel_to_latent(im, self.pipe) for im in covers])
        if (
            targets.shape != start.shape
            or targets.dtype != torch.float32
            or start.dtype != torch.float32
        ):
            raise ValueError("Wrong public pipeline precision")
        z = torch.nn.Parameter(start.detach().clone())
        optimizer = torch.optim.Adam([z], lr=LR)
        prompts = self.empty.expand(len(covers), -1, -1).contiguous()
        started = time.monotonic()
        for step in range(1, STEPS + 1):
            optimizer.zero_grad()
            inverse = self.diff(
                z, "", prompt_embeds=prompts, guidance_scale=1.0, num_inference_steps=50
            )
            # Each cover receives exactly its own mean-squared error gradient.
            per_image = (
                torch.nn.functional.mse_loss(inverse, targets, reduction="none").flatten(1).mean(1)
            )
            loss = per_image.sum()
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite published objective")
            loss.backward()
            optimizer.step()
            if step == 1 or step % 5 == 0:
                torch.cuda.synchronize()
                print(
                    "Imprint-F",
                    len(covers),
                    "updates",
                    step,
                    "wall",
                    round(time.monotonic() - started, 2),
                    flush=True,
                )
        return self.lib.latent_to_pil(z, self.pipe)


def run(work, method, starts, batch, wait):
    import fcntl

    dependencies(work)
    lock(work / "imprint/plan.json", plan())
    if batch not in (1, 2, 4) or not starts or len(set(starts)) != len(starts):
        raise ValueError("Unexpected image batch size or positions")
    inputs_by_group = {i: material(work, method, i) for i in starts}
    engine.ready(wait)
    solver = PublishedImprint(work)
    for first, (refs, covers, inputs) in inputs_by_group.items():
        file = result_file(work, method, first)
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.with_suffix(".lock").open("ab") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not file.exists():
                begin = time.monotonic()
                out = []
                for k in range(0, 4, batch):
                    out.extend(solver.generate(refs[k : k + batch], covers[k : k + batch]))
                elapsed = time.monotonic() - begin
                save(
                    file,
                    inputs=digest(inputs),
                    pixels=pixel_digest(out),
                    images=np.stack([np.asarray(x) for x in out]),
                    time=elapsed,
                    steps=STEPS,
                )
            outputs, elapsed = restored(file, inputs)
            quality(covers, outputs)
            print("complete", method, first, "seconds", round(elapsed, 2), flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("method", choices=(*METHODS, "register"))
    cli.add_argument("--first", type=int, choices=STARTS, default=0)
    cli.add_argument("--groups", type=int, choices=range(1, 5), default=1)
    cli.add_argument("--batch", type=int, choices=(1, 2, 4), default=4)
    cli.add_argument("--wait", type=int, default=0)
    args = cli.parse_args()
    os.umask(0o077)
    if args.method == "register":
        dependencies(args.work)
        lock(args.work / "imprint/plan.json", plan())
        print("registered", digest(plan()))
    else:
        if load(args.work / "imprint/plan.json") != plan():
            raise ValueError("Changed protocol")
        pos = STARTS.index(args.first)
        groups = STARTS[pos : pos + args.groups]
        if len(groups) != args.groups:
            raise ValueError("Incomplete group request")
        run(args.work, args.method, groups, args.batch, args.wait)


if __name__ == "__main__":
    main()
