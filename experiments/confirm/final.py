"""Replay the held-out evaluation and validate each natural-image receipt."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.sd21.archive import HOME, calibration, check_obs, require, validate
from experiments.sd21.controls import DRAWS, RANDOM_SEED
from experiments.sd21.protocol import hash_bytes
from experiments.sd21.replay import SYMBOL, as_csv, as_json, publish
from pilotbind.blind import Observation
from pilotbind.decision import decide

from .analysis import MEASURES, evaluate, grouped_controls
from .holdout import code_pin, deployed, natural_blocks, read_sealed
from .panels import HOLDOUT_HASH, PHOTO_HASH, holdout_blocks, holdout_table
from .replay import packed
from .run import CONDITIONS

DEST = HOME / "evidence" / "holdout"


def read_final(folder, profile, policy, pin):
    spec = holdout_table()
    hashes = {}
    source_rows = []
    arm = "instance" if policy.instance_only else "main"
    for block, positions in holdout_blocks():
        path = folder / f"{block}.json.gz"
        rows = read_sealed(path, pin, HOLDOUT_HASH, block, profile)
        validate(rows, "sources", block, positions, arm, spec["sources"], conditions=CONDITIONS)
        source_rows.extend(rows)
        hashes[path.name] = hash_bytes(path.read_bytes())
    decisions = []
    for block, batch in natural_blocks():
        path = folder / f"{block}.json.gz"
        rows = read_sealed(path, pin, PHOTO_HASH, block, profile)
        hashes[path.name] = hash_bytes(path.read_bytes())
        for item, ref in zip(rows, batch, strict=True):
            require(
                item["position"] == ref["position"] and item["file"] == ref["file_sha256"],
                "Natural-image mismatch",
            )
            obs = Observation.parse(item["observation"])
            check_obs(obs, arm)
            decision = decide(obs, policy)
            decisions.append(
                {
                    "block": block,
                    "position": item["position"],
                    "status": obs.status,
                    "verdict": SYMBOL[decision.verdict],
                    "reason": decision.reason,
                }
            )
    return source_rows, decisions, hashes


def compute(folder=DEST / "blocks", pin=None):
    profile, policy = deployed()
    pin = pin or code_pin(policy)
    rows, decisions, hashes = read_final(folder, profile, policy, pin)
    arm = "instance" if policy.instance_only else "main"
    metrics, scored, per_source = evaluate(rows, policy)
    controls = grouped_controls(rows, calibration()[0][arm], policy)
    counts = Counter(r["verdict"] for r in decisions)
    natural = {"n": len(decisions), **{s: counts[s] for s in SYMBOL.values()}}
    blocks = per_source.reshape(-1, 4, len(MEASURES)).mean(axis=1)
    report = {
        "chosen": profile,
        "code": pin,
        "source_sha256": HOLDOUT_HASH,
        "natural_sha256": PHOTO_HASH,
        "block_sha256": hashes,
        "method": metrics,
        "natural": natural,
        "by_key": {k: np.round(blocks[:, j], 12).tolist() for j, k in enumerate(MEASURES)},
    }
    return {
        "summary.json": as_json(report),
        "queries.csv": as_csv(scored),
        "natural.csv": as_csv(decisions),
        "controls.json": packed({"seed": RANDOM_SEED, "draws": DRAWS, "method": controls}),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEST / "blocks")
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument(
        "--code-pin", help="SHA-256 of the frozen holdout acquisition program and policy"
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    publish(compute(args.input, args.code_pin), args.out, args.check)


if __name__ == "__main__":
    main()
