"""Acquire one unmodified K1 and K4 release per fresh source, with disjoint random streams."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from pathlib import Path

from experiments.sd21.idle import reserve
from experiments.sd21.prepare import prepare
from experiments.sd21.protocol import ARMS, EDITS, REPROMPT, digest, hash_bytes, source_table, trial_key
from experiments.sd21.run import acquire, code_digest, write_locked
from pilotbind.images import Assets, Backend

ROOT = Path(__file__).resolve().parent
MANIFEST = "0cbe80d4fc968900b4eb39601740ccba3f23d7f796b9a93b505c8d68d96ad5aa"
SIZE = 64
COHORTS = ("sources", "alternate0", "alternate1", "alternate2")
REPLACEMENT = {f"{model}_{j}": (model, f"alternate{j}", 0) for j in range(3) for model in REPROMPT}
CONDITIONS = ("clean", *EDITS, "regen06", *REPLACEMENT)


def table():
    data = (ROOT / "sources.json").read_bytes().replace(b"\r\n", b"\n")
    if hash_bytes(data) != MANIFEST:
        raise ValueError("Confirmation manifest changed")
    records = json.loads(data)
    groups = {c: [r for r in records if r["group"] == c] for c in COHORTS}
    if len(records) != 4 * SIZE or any(len(v) != SIZE for v in groups.values()):
        raise ValueError("Incomplete cohort")
    prior = [r for gs in source_table().values() for r in gs]
    for field in ("uid", "sha256"):
        values = {r[field] for r in records}
        if len(values) != 4 * SIZE or any(r[field] in values for r in prior):
            raise ValueError("Source overlap")
    return groups


def blocks():
    for b in range(SIZE // 4):
        yield f"confirm-{b:02d}", list(range(b * 4, b * 4 + 4))


def fingerprint():
    return digest(
        {
            "engine": code_digest(),
            "study": hash_bytes(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
        }
    )


def read(path, pin, block, positions, arm, spec):
    doc = json.loads(gzip.decompress(path.read_bytes()))
    if doc["sources"] != MANIFEST or doc["code"] != pin or doc["data"] != digest(doc["rows"]):
        raise ValueError("Changed study receipt")
    rows = doc["rows"]
    actual = [(r["block"], r["arm"], r["group"], r["position"], r["uid"], r["condition"]) for r in rows]
    expected = [
        (block, arm, "sources", p, spec["sources"][p]["uid"], c) for p in positions for c in CONDITIONS
    ]
    if actual != expected:
        raise ValueError("Incomplete or misassigned block")
    return rows


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--captions", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--check-inputs", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    spec = table()
    panel = prepare(json.loads(args.captions.read_bytes())["annotations"], {}, spec)
    prompts = {k: [r["prompt"] for r in group] for k, group in panel.items()}
    pin = fingerprint()
    print("sources", SIZE, "conditions", len(CONDITIONS), "pin", pin, flush=True)
    if args.check_inputs:
        return
    reserve()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    model = None
    start = time.monotonic()
    for block, positions in blocks():
        key, other = trial_key(block), trial_key(block + "/wrong")
        drafts = []
        for arm in ARMS:
            path = out / f"{block}-{arm}.json.gz"
            if not path.exists():
                if model is None:
                    model = Backend(Assets.from_env(transfer=True))
                rows = acquire(
                    model,
                    prompts,
                    key,
                    block,
                    "sources",
                    positions,
                    arm,
                    other,
                    panel=(CONDITIONS, spec["sources"], REPLACEMENT),
                )
                record = {"sources": MANIFEST, "code": pin, "data": digest(rows), "rows": rows}
                write_locked(path, record, compressed=True)
            rows = read(path, pin, block, positions, arm, spec)
            drafts.append([r["audit"]["draft_hash"] for r in rows if r["condition"] == "clean"])
            print("complete", block, arm, len(rows), round(time.monotonic() - start), flush=True)
        if drafts[0] != drafts[1]:
            raise ValueError("Different initial drafts in paired arms")
    print("finished", pin, round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    main()
