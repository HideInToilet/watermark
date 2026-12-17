"""Paired, blind time-state readout on the development inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.sd21.run import write_locked
from pilotbind.channel import WEIGHTS, Sketch
from pilotbind.descriptors import drift
from pilotbind.recovery.multitime import equalize, projected_scores, recover, states
from pilotbind.trajectory import STEPS

from .develop import dev_key


def measure(d):
    rows = json.loads((d / "rows.json").read_bytes())
    key = dev_key(d.name, rows[0]["arm"])
    sources = [r for r in rows if r["task"] == "clean"]
    records = {}
    for task in dict.fromkeys(r["task"] for r in rows):
        with np.load(d / f"{task}.npz", allow_pickle=False) as f:
            records[task] = {k: f[k] for k in [*WEIGHTS, "traces", "purified", "query_hash"]}
    for i, source in enumerate(sources):
        cache = {}
        for task, data in records.items():
            raw = next(r for r in rows if r["task"] == task and r["position"] == source["position"])
            if raw["hash"] != str(data["query_hash"][i]):
                raise ValueError("Mixed query")
            x = states(dict(zip(STEPS, data["traces"][i], strict=True)))
            frame = recover(key, x)
            row = {
                "block": d.name,
                "position": source["position"],
                "task": task,
                "query": raw["hash"],
                "expected": source["expected"],
                "index": None,
                "view": None,
            }
            if frame is not None:
                if frame.index not in cache:
                    cache[frame.index] = Sketch(key.k_prng, frame.index, cache=True)
                sketch = cache[frame.index]
                ref = sketch.reference(frame.signs)
                desc = {k: data[k][i] for k in WEIGHTS}
                row.update(
                    index=frame.index, view=frame.view, pc=drift(desc["sscd"], data["purified"][i])
                )
                for mode, values in (
                    ("raw", x[-1].ravel()),
                    ("early", x[1].ravel()),
                    ("fused", equalize(x, ref)),
                ):
                    row[mode] = projected_scores(values, sketch, frame.signs, desc)
            yield row


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("path", type=Path)
    args = cli.parse_args()
    for source in sorted(args.path.glob("*/rows.json")):
        dest = source.parent / "equalized.json"
        if dest.exists():
            continue
        data = list(measure(source.parent))
        write_locked(dest, data)
        print(source.parent.name, len(data), sum(r["index"] is None for r in data))
    print("complete")


if __name__ == "__main__":
    main()
