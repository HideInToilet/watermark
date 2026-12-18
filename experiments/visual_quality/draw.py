"""Finite batches of clean releases only. Never resample using detector or quality scores."""

from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.budget import engine
from experiments.budget.calibrated import system_for
from experiments.budget.protocol import arm, lock
from experiments.frontier.controls import pixel_digest, unmarked
from experiments.frontier.recover import save
from experiments.frontier.suite import load
from experiments.sd21.protocol import digest
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend

from . import cohort
from .features import server


def folder(work, trial):
    return work / "image_quality" / f"draw{trial}"


def order(unit, trial):
    if unit not in range(len(cohort.UNITS)) or trial not in cohort.REPLICATES:
        raise ValueError("Invalid segment or seed")
    items = cohort.ISSUERS if trial == 0 else cohort.ISSUERS[::-1]
    k = unit % len(items)
    return items[k:] + items[:k]


def picture(work, trial, m, i):
    return folder(work, trial) / "images" / m / f"{i:04d}.npz"


def identity(tag, trial, m, i):
    if trial not in cohort.REPLICATES or m not in cohort.ISSUERS or i % 4 or not 0 <= i < cohort.N:
        raise ValueError("Misaligned or invalid release")
    return digest({"plan": tag, "trial": trial, "method": m, "first": i})


def recovered(file, tag, trial, m, i):
    with np.load(file, allow_pickle=False) as z:
        pixels = z["images"]
        if (
            str(z["identity"]) != identity(tag, trial, m, i)
            or pixels.dtype != np.uint8
            or pixels.shape != (4, 512, 512, 3)
        ):
            raise ValueError("Invalid quality release")
        images = [Image.fromarray(a) for a in pixels]
        if pixel_digest(images) != z["pixels"].tolist() or len(set(z["pixels"].tolist())) != 4:
            raise ValueError("Duplicate or changed quality RGB data")
    return images


def release(backend, system, m, trial, rows, i):
    batch = [{**rows[x], **cohort.case(x, trial)} for x in range(i, i + 4)]
    if m == "unsigned":
        return backend.generate(
            [a["text"] for a in batch], np.stack([unmarked(a["seed"]) for a in batch])
        )
    keys = [cohort.groupkey(m, trial, r["key"]) for r in batch]
    return system.generate(batch, keys)


def one(work, trial, m, rows, tag, first, end):
    backend = system = None
    start = time.monotonic()
    pixels = []
    for i in range(first, end, 4):
        f = picture(work, trial, m, i)
        if not f.exists():
            if backend is None:
                backend = LiteBackend(Assets.from_env(instance_only=m == "seal"))
                if m != "unsigned":
                    system = system_for(m, backend, arm(m)[1])
            images = release(backend, system, m, trial, rows, i)
            f.parent.mkdir(parents=True, exist_ok=True)
            save(
                f,
                identity=identity(tag, trial, m, i),
                images=np.stack([np.asarray(im) for im in images]),
                pixels=pixel_digest(images),
            )
        images = recovered(f, tag, trial, m, i)
        pixels.extend(pixel_digest(images))
        if (i + 4 - first) % 40 == 0 or i + 4 == end:
            print(
                "quality",
                trial,
                m,
                i + 4,
                "of",
                end,
                "elapsed",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    if len(set(pixels)) != end - first:
        raise ValueError("Repeated pictures within a segment")
    return digest(pixels)


def marker(work, trial, unit):
    return folder(work, trial) / "complete" / f"{unit:02d}.json"


def receipt(tag, trial, unit, hashes):
    if set(hashes) != set(cohort.ISSUERS):
        raise ValueError("Missing arm")
    return {"trial": trial, "segment": unit, "methods": hashes, "plan": tag}


def acquire(work, trial, limit, wait):
    import fcntl

    server()
    rows, tag = cohort.read(work)
    if trial not in cohort.REPLICATES or not 1 <= limit <= len(cohort.UNITS):
        raise ValueError("Unexpected seed or number of segments")
    if trial > 0 and not all(marker(work, trial - 1, u).is_file() for u in range(len(cohort.UNITS))):
        raise ValueError("Finish the complete preceding replicate before repeating")
    engine.ready(wait)
    import torch

    done = 0
    for unit, (first, end) in enumerate(cohort.UNITS):
        mark = marker(work, trial, unit)
        if mark.exists():
            continue
        mark.parent.mkdir(parents=True, exist_ok=True)
        with mark.with_suffix(".lock").open("ab") as held:
            try:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if mark.exists():
                continue
            print("segment", unit, first, end, "seed", trial, flush=True)
            hashes = {}
            for m in order(unit, trial):
                hashes[m] = one(work, trial, m, rows, tag, first, end)
                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()
                if torch.cuda.memory_allocated() > 128 * 1024**2:
                    raise RuntimeError("Unexpected GPU allocation after releasing generator")
            record = receipt(tag, trial, unit, hashes)
            lock(mark, record)
            if load(mark) != record:
                raise ValueError("Failed quality receipt verification")
            done += 1
            print("segment complete", unit, digest(record), flush=True)
        if done == limit:
            break
    print("quality run complete", trial, done, flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("trial", type=int, choices=cohort.REPLICATES)
    cli.add_argument("--segments", type=int, default=len(cohort.UNITS))
    cli.add_argument("--wait", type=int, default=0)
    args = cli.parse_args()
    os.umask(0o077)
    acquire(args.work, args.trial, args.segments, args.wait)


if __name__ == "__main__":
    main()
