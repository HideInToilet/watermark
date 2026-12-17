"""Generate independent recovery errors under each of the five paired edits."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from experiments.sd21.idle import reserve
from experiments.sd21.protocol import digest, hash_bytes, transforms
from pilotbind.images import Assets, Backend

from .controls import BATCH, pixel_digest, unmarked
from .eigen_codec import full_latent
from .eigen_inputs import PUBLIC, STAGES, read
from .panels import ROOT, secret
from .recover import save
from .suite import EDITS


def signature():
    files = [
        ROOT / (s + ".py")
        for s in (
            "controls",
            "eigen_codec",
            "eigen_inputs",
            "eigen_prepare",
            "panels",
            "recover",
            "sembind_signs",
        )
    ] + [
        ROOT.parent / "sd21" / "protocol.py",
        ROOT.parents[1] / "pilotbind" / "images.py",
        ROOT / "environment.json",
        PUBLIC,
    ]
    return digest(
        {
            "edits": list(EDITS),
            "files": {
                p.name: hash_bytes(
                    p.read_bytes() if p == PUBLIC else p.read_bytes().replace(b"\r\n", b"\n")
                )
                for p in files
            },
        }
    )


def location(work, phase, first):
    return work / "eigen_data" / phase / f"{first:04d}.npz"


def initial(row):
    if row["marked"]:
        return full_latent(secret(f"eigen/basis/{row['position'] // 20}"), row["seed"])
    return unmarked(row["seed"])


def verify_shard(path, rows, stamp):
    phase = rows[0]["phase"]
    with np.load(path, allow_pickle=False) as f:
        z = f["z"]
        endpoints = f["endpoints"]
        pixels = f["queries"]
        if (
            str(f["signature"]) != stamp
            or str(f["phase"]) != phase
            or f["edits"].tolist() != list(EDITS)
            or f["positions"].tolist() != [r["position"] for r in rows]
            or f["references"].tolist() != [r["sha256"] for r in rows]
            or not np.array_equal(z, np.stack([initial(r) for r in rows]))
            or endpoints.shape != (len(rows), len(EDITS), 4, 64, 64)
            or endpoints.dtype != np.float32
            or not np.isfinite(endpoints).all()
            or pixels.shape != (len(rows), 1 + len(EDITS))
            or str(f["checksum"]) != hash_bytes(endpoints.tobytes() + pixels.tobytes())
        ):
            raise ValueError(f"Receiver data mismatch in {path}")
    return z, endpoints


def generate(backend, work, rows, stamp):
    path = location(work, rows[0]["phase"], rows[0]["position"])
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        z = np.stack([initial(r) for r in rows])
        original = backend.generate([r["text"] for r in rows], z)
        refs = [pixel_digest(original)]
        endpoints = []
        for task in EDITS:
            images = [
                transforms(im, task, f"paired/{r['seed']}/{task}")
                for im, r in zip(original, rows, strict=True)
            ]
            refs.append(pixel_digest(images))
            endpoints.append([trace[50] for trace in backend.invert(images)])
        xs = np.stack(endpoints, axis=1)
        hashes = np.array(refs).T.copy()
        save(
            path,
            signature=stamp,
            phase=rows[0]["phase"],
            edits=EDITS,
            positions=[r["position"] for r in rows],
            references=[r["sha256"] for r in rows],
            z=z,
            endpoints=xs,
            queries=hashes,
            checksum=hash_bytes(xs.tobytes() + hashes.tobytes()),
        )
    verify_shard(path, rows, stamp)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("--first", type=int, required=True)
    cli.add_argument("--stop", type=int, required=True)
    args = cli.parse_args()
    os.umask(0o077)
    if (
        not 0 <= args.first < args.stop <= sum(STAGES.values())
        or args.first % BATCH
        or args.stop % BATCH
    ):
        raise ValueError("Use a complete range on the receiver input table")
    parts = read(args.work)
    rows = [r for k in STAGES for r in parts[k]]
    stamp = signature()
    reserve()
    backend = Backend(Assets.from_env(instance_only=True))
    start = time.monotonic()
    print("receiver", stamp, args.first, args.stop)
    for i in range(args.first, args.stop, BATCH):
        batch = rows[i : i + BATCH]
        generate(backend, args.work, batch, stamp)
        if i == args.first or (i + BATCH - args.first) % 20 == 0:
            print(batch[0]["phase"], i + BATCH, "of", args.stop, round(time.monotonic() - start))
    print("complete", args.first, args.stop, round(time.monotonic() - start))


if __name__ == "__main__":
    main()
