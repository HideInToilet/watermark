"""Independent SD 2.1 draws in fixed order for semantic selection and quality references."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.sd21.idle import reserve
from pilotbind.images import Assets, Backend

from .controls import BATCH, pixel_digest, unmarked
from .inputs import PANEL_SHA, prompts
from .panels import number
from .recover import save


def seeds(rows, draw):
    if not 0 <= draw < 32:
        raise ValueError("Invalid candidate number")
    return [r["seed"] if draw == 0 else number(f"pool/{r['seed']}/{draw}") for r in rows]


def file(work, rows, draw):
    first = rows[0]
    return work / "pool" / first["phase"] / f"{first['position']:04d}" / f"{draw:02d}.npz"


def sample(backend, work, rows, draw):
    path = file(work, rows, draw)
    values = seeds(rows, draw)
    references = [r["sha256"] for r in rows]
    if not path.exists():
        if backend is None:
            raise FileNotFoundError(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        t = time.perf_counter()
        images = backend.generate([r["text"] for r in rows], np.stack([unmarked(s) for s in values]))
        elapsed = time.perf_counter() - t
        save(
            path,
            panel=PANEL_SHA,
            references=references,
            draw=draw,
            seeds=np.array(values, dtype=np.uint64),
            images=np.stack([np.asarray(im) for im in images]),
            hashes=pixel_digest(images),
            seconds=elapsed,
        )
    with np.load(path, allow_pickle=False) as f:
        images = [Image.fromarray(x) for x in f["images"]]
        dt = float(f["seconds"])
        if (
            str(f["panel"]) != PANEL_SHA
            or f["references"].tolist() != references
            or f["seeds"].tolist() != values
            or int(f["draw"]) != draw
            or f["hashes"].tolist() != pixel_digest(images)
            or not np.isfinite(dt)
            or dt < 0
        ):
            raise ValueError("Mismatched unsigned candidate batch")
    return images, dt


def release(backend, work, adapter, rows, key):
    draws = [sample(backend, work, rows, i) for i in range(adapter.draws)]
    pool, costs = zip(*draws, strict=True)
    start = time.monotonic()
    images = adapter.issue_pool(key, [r["seed"] for r in rows], pool)
    return images, {
        "draws": adapter.draws,
        "draw_seconds": sum(costs),
        "select_seconds": time.monotonic() - start,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("phase", choices=("dev", "cal", "test"))
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--stop", type=int, required=True)
    p.add_argument("--draws", type=int, default=32, choices=(1, 8, 16, 32))
    args = p.parse_args()
    os.umask(0o077)
    rows = prompts(args.work, args.phase)
    if args.phase == "test":
        from .expanded import FIRST, expanded_prompts
        from .study import require_points
        from .suite import fingerprint

        require_points(args.work, fingerprint("test"))
        if args.stop > FIRST and args.draws > 1:
            raise ValueError("Only an unsigned reference is needed outside the common set")
        rows = expanded_prompts(args.work)
    if not 0 <= args.first < args.stop <= len(rows) or args.first % BATCH or args.stop % BATCH:
        raise ValueError("Invalid sample range")
    reserve()
    backend = Backend(Assets.from_env(instance_only=True))
    started = time.monotonic()
    for i in range(args.first, args.stop, BATCH):
        for j in range(args.draws):
            sample(backend, args.work, rows[i : i + BATCH], j)
        print("pool", args.phase, i, args.draws, round(time.monotonic() - started))
    print("complete", args.phase, args.first, args.stop)


if __name__ == "__main__":
    main()
