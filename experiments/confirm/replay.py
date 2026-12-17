"""Reproduce every paired selection decision from the archived blind measurements."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from experiments.sd21.archive import HOME, calibration, require, validate
from experiments.sd21.controls import DRAWS, RANDOM_SEED
from experiments.sd21.protocol import ARMS, hash_bytes
from experiments.sd21.replay import as_csv, as_json, publish

from .analysis import REPEATS, SEED, compare, evaluate, grouped_controls
from .run import CONDITIONS, MANIFEST, blocks, read, table
from .selection import profiles, select

PIN = "fee182785ef0248457c9decf8f7257546c9e256087639d383e9c56af168731cf"
ACQUISITION = "f83f08e60f2cec031096d946fb91524224d9d911"
DEST = HOME / "evidence" / "selection"


def load_panel(folder, pin=PIN):
    spec = table()
    records = {arm: [] for arm in ARMS}
    hashes = {}
    for block, positions in blocks():
        drafts = []
        for arm in ARMS:
            f = folder / f"{block}-{arm}.json.gz"
            rows = read(f, pin, block, positions, arm, spec)
            hashes[f.name] = hash_bytes(f.read_bytes())
            validate(rows, "sources", block, positions, arm, spec["sources"], conditions=CONDITIONS)
            records[arm].extend(rows)
            drafts.append([r["audit"]["draft_hash"] for r in rows if r["condition"] == "clean"])
        require(drafts[0] == drafts[1], "Paired drafts differ")
    return records, hashes


def packed(doc):
    return (
        json.dumps(doc, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode()


def compute(folder=DEST / "blocks", pin=PIN):
    records, hashes = load_panel(folder, pin)
    cal, _ = calibration()
    policies = profiles(cal)
    results, data, vectors, controls = {}, [], {}, {}
    for name, policy in policies.items():
        arm = "instance" if policy.instance_only else "main"
        metrics, scored, per_source = evaluate(records[arm], policy)
        results[name] = metrics
        vectors[name] = per_source
        data.extend({"profile": name, **r} for r in scored)
        controls[name] = grouped_controls(records[arm], cal[arm], policy)
    selected = select(results)
    report = {
        "chosen": selected,
        "acquisition": ACQUISITION if pin == PIN else None,
        "code": pin,
        "source_sha256": MANIFEST,
        "block_sha256": hashes,
        "profiles": results,
        "bootstrap_seed": SEED,
        "resamples": REPEATS,
        "paired": {
            f"{l}_minus_{r}": compare(vectors[l], vectors[r])
            for l, r in itertools.combinations(policies, 2)
        },
    }
    files = {
        "summary.json": as_json(report),
        "queries.csv": as_csv(data),
        "controls.json": packed({"seed": RANDOM_SEED, "draws": DRAWS, "profiles": controls}),
    }
    if selected is not None:
        files["policy.json"] = as_json(policies[selected].to_dict())
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEST / "blocks")
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--code-pin", default=PIN)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs = compute(args.input, args.code_pin)
    publish(outputs, args.out, args.check)
    selected = json.loads(outputs["summary.json"])["chosen"]
    print("Selected", selected)
    if selected is None:
        raise RuntimeError("No setting met all preregistered criteria")


if __name__ == "__main__":
    main()
