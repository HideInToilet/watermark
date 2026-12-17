"""One bank of unmarked controls per split, independent of all signature methods."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.sd21.idle import reserve
from experiments.sd21.protocol import hash_bytes
from pilotbind.images import Assets, Backend, image512
from pilotbind.trajectory import STEPS

from .inputs import PANEL_SHA, prompts
from .panels import NEGATIVE
from .recover import save

BATCH = 4


def unmarked(seed):
    return np.random.default_rng(seed).standard_normal((4, 64, 64), dtype=np.float32)


def pixel_digest(images):
    if any(im.mode != "RGB" or im.size != (512, 512) for im in images):
        raise ValueError("Expected lossless 512-pixel RGB handoff")
    return [hash_bytes(im.tobytes()) for im in images]


def natural(root, row):
    f = root / row["file"]
    if hash_bytes(f.read_bytes()) != row["sha256"]:
        raise ValueError("Unrecognized natural reference")
    with Image.open(f) as im:
        return image512(im)


def load_batch(file, rows):
    with np.load(file, allow_pickle=False) as data:
        if (
            str(data["panel"]) != PANEL_SHA
            or str(data["split"]) != rows[0]["phase"]
            or data["positions"].tolist() != [r["position"] for r in rows]
            or data["references"].tolist() != [r["sha256"] for r in rows]
            or data["steps"].tolist() != list(STEPS)
        ):
            raise ValueError("Control batch disagrees with the panel")
        pix, data_paths = data["pixels"], data["traces"]
        if (
            pix.dtype != np.uint8
            or pix.shape != (len(rows), 512, 512, 3)
            or data_paths.shape != (len(rows), len(STEPS), 4, 64, 64)
            or data_paths.dtype != np.float32
            or not np.isfinite(data_paths).all()
        ):
            raise ValueError("Invalid control batch")
        images = [Image.fromarray(x) for x in pix]
        if data["queries"].tolist() != pixel_digest(images) or str(data["inversion"]) != hash_bytes(
            data_paths.tobytes()
        ):
            raise ValueError("Corrupted control images or traces")
    return images, [dict(zip(STEPS, t, strict=True)) for t in data_paths]


def generate(backend, root, directory, rows):
    start = time.monotonic()
    directory.mkdir(exist_ok=True, parents=True)
    for first in range(0, len(rows), BATCH):
        batch = rows[first : first + BATCH]
        file = directory / f"{first:04d}.npz"
        if not file.exists():
            if batch[0]["dataset"] == "natural":
                images = [natural(root, r) for r in batch]
            else:
                images = backend.generate(
                    [r["text"] for r in batch], np.stack([unmarked(r["seed"]) for r in batch])
                )
            traces = np.stack([[path[t] for t in STEPS] for path in backend.invert(images)])
            save(
                file,
                panel=PANEL_SHA,
                split=batch[0]["phase"],
                positions=[r["position"] for r in batch],
                references=[r["sha256"] for r in batch],
                pixels=np.stack([np.asarray(im) for im in images]),
                traces=traces,
                steps=STEPS,
                queries=pixel_digest(images),
                inversion=hash_bytes(traces.tobytes()),
            )
        load_batch(file, batch)
        if first == 0 or (first + len(batch)) % 20 == 0:
            print(
                batch[0]["phase"], first + len(batch), "of", len(rows), round(time.monotonic() - start)
            )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("phase", choices=NEGATIVE)
    args = cli.parse_args()
    os.umask(0o077)
    rows = prompts(args.work, args.phase)
    reserve()
    backend = Backend(Assets.from_env(instance_only=True))
    generate(
        backend, Path(os.environ["PILOTBIND_NULL_IMAGES"]), args.work / "controls" / args.phase, rows
    )
    print("complete", args.phase, len(rows))


if __name__ == "__main__":
    main()
