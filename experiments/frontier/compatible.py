"""Verify existing issuance using temporal header estimates and the original owner gate."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.sd21.protocol import trial_key
from experiments.sd21.run import write_locked
from pilotbind.blind import Reader
from pilotbind.carrier import latent_to_dct
from pilotbind.channel import WEIGHTS
from pilotbind.decision import Policy, decide
from pilotbind.recovery.legacy import TemporalReaderKey
from pilotbind.recovery.multitime import equalize, projected_scores, states
from pilotbind.trajectory import STEPS

from .recover import TASKS


def measure(directory, policy, allow_restore):
    from pilotbind.channel import Sketch

    key = trial_key(directory.name)
    ids = np.load(directory / "issue.npz", allow_pickle=False)["ids"]
    inputs = {}
    for task in TASKS:
        with np.load(directory / f"{task}.npz", allow_pickle=False) as f:
            if int(f["matches"]) != len(ids):
                raise ValueError("Pixel mismatch with original releases")
            inputs[task] = {k: f[k] for k in [*WEIGHTS, "purified", "traces", "query_hash"]}
        other = directory / f"{task}-mid.npz"
        if allow_restore and other.exists():
            with np.load(other, allow_pickle=False) as f:
                if not np.array_equal(f["query_hash"], inputs[task]["query_hash"]):
                    raise ValueError("Restored query differs from the original")
                inputs[task]["restored"] = f["traces"][:, -1]
    for i, expected in enumerate(ids):
        cache = {}
        for task, data in inputs.items():
            trace = dict(zip(STEPS, data["traces"][i], strict=True))
            used = []

            def restore(data=data, i=i, log=used):
                log.append("restore")
                return latent_to_dct(data["restored"][i])

            wrapped = TemporalReaderKey(key, trace, restore if "restored" in data else None)
            descriptor = {k: data[k][i] for k in WEIGHTS}
            obs = Reader(wrapped).read(trace, descriptor, data["purified"][i])
            dec = decide(obs, policy)
            row = {
                "block": directory.name,
                "query": str(data["query_hash"][i]),
                "condition": task,
                "expected": int(expected),
                "index": obs.index,
                "decision": dec.verdict,
                "reason": dec.reason,
                "restoration_used": bool(used),
            }
            if obs.index is not None:
                if obs.index not in cache:
                    cache[obs.index] = Sketch(key.k_prng, obs.index, cache=True)
                sketch = cache[obs.index]
                x = states(trace)
                signs = wrapped.decode_blind(x[-1].ravel())["sigma_hat"]
                estimate = equalize(x, sketch.reference(signs))
                row["fused"] = projected_scores(estimate, sketch, signs, descriptor)
                row["pc"] = obs.pc
            yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("--prefix", choices=["holdout", "confirm"], required=True)
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--partition", nargs=2, type=int, default=(0, 1))
    args = parser.parse_args()
    policy = Policy.load(Path(__file__).resolve().parents[2] / "pilotbind/policy.json")
    dest = args.out or args.work / ("temporal_repaired" if args.restore else "temporal")
    dest.mkdir(exist_ok=True)
    rows = []
    start, step = args.partition
    sources = sorted((args.work / "dev").glob(f"{args.prefix}-*/issue.npz"))
    for p in sources[start::step]:
        out = dest / (p.parent.name + ".json")
        if not out.exists():
            write_locked(out, list(measure(p.parent, policy, args.restore)))
        rows.extend(json.loads(out.read_bytes()))
        print(p.parent.name, len(rows))
    print("complete", Counter((r["condition"], r["reason"]) for r in rows))


if __name__ == "__main__":
    main()
