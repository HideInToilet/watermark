"""Shared unmarked images. No keys, scores, or prompt text in the pixel cache."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.frontier.controls import load_batch, natural, pixel_digest, unmarked
from experiments.frontier.recover import save
from experiments.frontier.run import cache, read_cache
from experiments.frontier.suite import load, save_once
from experiments.sd21.protocol import digest

from .engine import master, observations, record, score_file, timed, validate
from .protocol import CANDIDATE, protocol


def identity(rows, reference):
    return digest(
        {
            "protocol": digest(protocol()),
            "reference": reference,
            "source": [[r["position"], r["seed"], r["sha256"]] for r in rows],
        }
    )


def unsigned(backend, directory, batch, reference=False):
    """Recover a shared RGB query, with a common 50-step trajectory for controls."""
    first = batch[0]["position"]
    if len(batch) != 4 or first % 4 or any(r["position"] != first + j for j, r in enumerate(batch)):
        raise ValueError("Expected four ordered images")
    label = "unsigned" if reference else "negative"
    file = directory / "cache" / label / f"{first:04d}.npz"
    expected = "test" if reference else "null_test"
    if any(r["phase"] != expected for r in batch):
        raise ValueError("Unexpected control split")
    key = identity(batch, reference)
    if not file.exists():
        if backend is None:
            raise FileNotFoundError(file)
        file.parent.mkdir(exist_ok=True, parents=True)
        if batch[0]["dataset"] == "natural":
            photos = Path(os.environ["PILOTBIND_NULL_IMAGES"])
            images = [natural(photos, r) for r in batch]
        else:
            images = backend.generate(
                [r["text"] for r in batch], np.stack([unmarked(r["seed"]) for r in batch])
            )
        if reference:
            save(
                file,
                signature=key,
                images=np.stack([np.asarray(x) for x in images]),
                pixels=pixel_digest(images),
            )
        else:
            cache(file, key, images, backend.invert(images))
    if reference:
        with np.load(file, allow_pickle=False) as f:
            images = [Image.fromarray(x) for x in f["images"]]
            if str(f["signature"]) != key or f["pixels"].tolist() != pixel_digest(images):
                raise ValueError("Invalid unsigned reference")
        return images, None
    return read_cache(file, key)


def prepare(backend, work, rows, reference):
    start = time.monotonic()
    for j in range(0, len(rows), 4):
        unsigned(backend, work, rows[j : j + 4], reference)
        if j == 0 or (j + 4) % 20 == 0:
            print(
                "reference" if reference else "negative",
                rows[j]["position"] + 4,
                round(time.monotonic() - start),
            )


def score_controls(system, work, rows, signature, *, calibration):
    start = time.monotonic()
    method = system.method
    if calibration and method != CANDIDATE:
        raise ValueError("Baselines already have registered calibration observations")
    folder = work / ("calibration" if calibration else "negative")
    for j in range(0, len(rows), 4):
        group = rows[j : j + 4]
        first = group[0]["position"]
        file = score_file(folder, method, first)
        if not file.exists():
            if calibration:
                images, paths = load_batch(
                    work.parent / "frontier" / "controls" / "null_cal" / f"{first:04d}.npz", group
                )
            else:
                images, paths = unsigned(None, work, group)
            keys = [master(method, r) for r in group]
            timings = {}
            if system.steps != 50:
                paths, timings["invert"] = timed(
                    system.backend, system.backend.verification_path, images, system.steps
                )
            raw, timings["read"] = timed(system.backend, system.reader.score, images, paths, keys)
            readings = observations(group, "unmarked", images, paths, raw)
            data = record(method, system.variant, group, signature, readings, {"unmarked": timings})
            validate(data, method, system.variant, group, signature, null=True)
            save_once(file, data)
        validate(load(file), method, system.variant, group, signature, null=True)
        if j == 0 or (j + 4) % 40 == 0:
            print("controls", method, first + 4, round(time.monotonic() - start))
