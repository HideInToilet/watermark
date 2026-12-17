"""Paired fidelity descriptors on the verified 64-source comparison panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.sd21.archive import HOME, require
from experiments.sd21.protocol import ARMS, hash_bytes
from experiments.sd21.replay import as_csv, as_json, publish

from .analysis import REPEATS, SEED
from .quality import code_pin, expected, validate
from .replay import DEST as SELECTION
from .replay import load_panel
from .run import blocks

DEST = HOME / "evidence" / "quality"


def compute(folder=DEST / "blocks", pin=None):
    pin = pin or code_pin()
    refs = expected(load_panel(SELECTION / "blocks")[0])
    rows = []
    hashes = {}
    for block, positions in blocks():
        path = folder / f"{block}.json"
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        hashes[path.name] = hash_bytes(raw)
        record = json.loads(raw)
        require(record["code"] == pin, "Incorrect quality code")
        rows.extend(validate(record, refs, block, positions))
    ordered = {arm: [r for r in rows if r["arm"] == arm] for arm in ARMS}
    require(
        all([x["position"] for x in ordered[arm]] == list(range(64)) for arm in ARMS),
        "Unpaired quality",
    )
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, 16, size=(REPEATS, 16))
    summary = {"code": pin, "blocks": hashes, "sources": 64, "seed": SEED, "resamples": REPEATS}
    for measure in ("lpips", "rgb_mse", "psnr_db"):
        x = np.array([[r[measure] for r in ordered[arm]] for arm in ARMS], dtype=float)
        if np.any(~np.isfinite(x)):
            require(measure == "psnr_db", "Invalid measurement")
            summary[measure] = {"exact_matches": int(np.isnan(x).sum()), "mean": None}
            continue
        diff = x[0] - x[1]
        repeated = diff.reshape(16, 4).mean(axis=1)[indices].mean(axis=1)
        summary[measure] = {
            "mean": dict(zip(ARMS, x.mean(axis=1).tolist(), strict=True)),
            "median": dict(zip(ARMS, np.median(x, axis=1).tolist(), strict=True)),
            "four_minus_instance": float(diff.mean()),
            "interval": np.quantile(repeated, [0.025, 0.975]).tolist(),
            "four_lower": int(sum(diff < 0)),
            "tied": int(sum(diff == 0)),
            "four_higher": int(sum(diff > 0)),
        }
    return {"summary.json": as_json(summary), "pairs.csv": as_csv(rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEST / "blocks")
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--code-pin")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    publish(compute(args.input, args.code_pin), args.out, args.check)


if __name__ == "__main__":
    main()
