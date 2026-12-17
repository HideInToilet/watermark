"""Paired restoration on unmodified development releases. Keep the original policy fixed."""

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
from pilotbind.recovery.legacy import AdaptiveReaderKey
from pilotbind.trajectory import STEPS

from .recover import TASKS


def measure(d, policy):
    key = trial_key(d.name)
    ids = np.load(d / "issue.npz")["ids"]
    for task in TASKS:
        with np.load(d / f"{task}.npz") as f:
            if int(f["matches"]) != len(ids):
                raise ValueError("Pixel mismatch with legacy archive")
            data = {k: f[k] for k in [*WEIGHTS, "purified", "traces", "query_hash"]}
        view = d / f"{task}-mid.npz"
        restored = None
        if view.exists():
            with np.load(view) as alt:
                if not np.array_equal(alt["query_hash"], data["query_hash"]):
                    raise ValueError("Mixed restoration query")
                restored = alt["traces"]
        for i, trace in enumerate(data["traces"]):
            path = dict(zip(STEPS, trace, strict=True))
            callback = None
            if restored is not None:
                callback = lambda i=i, alt=restored: latent_to_dct(alt[i][-1])
            for method, reader in (
                ("fixed", key),
                ("adaptive", AdaptiveReaderKey(key)),
                ("restored", AdaptiveReaderKey(key, callback)),
            ):
                if method == "restored" and callback is None:
                    continue
                obs = Reader(reader).read(path, {k: data[k][i] for k in WEIGHTS}, data["purified"][i])
                dec = decide(obs, policy)
                yield {
                    "block": d.name,
                    "query": str(data["query_hash"][i]),
                    "expected": int(ids[i]),
                    "condition": task,
                    "decoder": method,
                    "index": obs.index,
                    "decision": dec.verdict,
                    "reason": dec.reason,
                }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("--prefix", choices=["holdout", "confirm"], required=True)
    args = cli.parse_args()
    policy = Policy.load(Path(__file__).resolve().parents[2] / "pilotbind/policy.json")
    dest = args.work / "legacy"
    dest.mkdir(exist_ok=True)
    rows = []
    for p in sorted((args.work / "dev").glob(f"{args.prefix}-*/issue.npz")):
        out = dest / (p.parent.name + ".json")
        if not out.exists():
            write_locked(out, list(measure(p.parent, policy)))
        rows.extend(json.loads(out.read_bytes()))
        print(p.parent.name, len(rows))
    for name in ("fixed", "adaptive", "restored"):
        for task in TASKS:
            items = [r for r in rows if r["condition"] == task and r["decoder"] == name]
            if items:
                print(
                    name,
                    task,
                    len(items),
                    Counter(r["reason"] for r in items),
                    "wrong",
                    sum(r["index"] is not None and r["index"] != r["expected"] for r in items),
                )
    print("complete")


if __name__ == "__main__":
    main()
