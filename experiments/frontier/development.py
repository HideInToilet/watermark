"""Archive numeric development observations and separate header recovery from verification."""

from __future__ import annotations

import argparse
import csv
import io
from collections import Counter, defaultdict
from pathlib import Path

from experiments.sd21.protocol import digest
from pilotbind.recovery.verified import decision

from .inputs import panel
from .points import collect
from .suite import BENIGN, OBSERVATIONS, QUERY, load, save_once

ARMS = {"trellis1": (1, False), "trellis2": (2, False), "compact2": (2, False), "trellis4": (4, True)}
LABELS = {"Watermarked": "W", "Unwatermarked": "N", "Unverified": "U", "Forged": "F"}


def block_names():
    for name, count in (("holdout", 8), ("confirm", 16)):
        for i in range(count):
            yield f"{name}-{i:02d}"


def archive(work):
    items = []
    for block in block_names():
        source = work / "legacy" / (block + ".json")
        old = [v for v in load(source) if v["decoder"] == "fixed"]
        updated = "temporal_repaired" if block.startswith("holdout") else "temporal_final"
        current = load(work / updated / (block + ".json"))
        refs = {(v["expected"], v["condition"]): v["query"] for v in old}
        if len(refs) != 24 or len(current) != 24:
            raise ValueError("Missing original development query")
        for arm, rows in [("v1", old), ("v1_temporal", current)]:
            for v in rows:
                if v["block"] != block or v["query"] != refs[v["expected"], v["condition"]]:
                    raise ValueError("Different RGB release for v1 readers")
                items.append(
                    {
                        "arm": arm,
                        "block": block,
                        "task": v["condition"],
                        "expected": v["expected"],
                        "query": v["query"],
                        "index_hat": v["index"],
                        "verdict": LABELS[v["decision"]],
                        "reason": v["reason"],
                        "restored": v.get("restoration_used", False),
                    }
                )
        for arm, (updates, damped) in ARMS.items():
            folder = work / arm / block
            init = load(folder / "rows.json")
            reads = load(folder / "equalized.json")
            if (
                len(init) != 32
                or len(reads) != 32
                or any(r["updates"] != updates or r.get("equilibrium", False) != damped for r in init)
            ):
                raise ValueError("Missing or unrecognized developmental arm")
            hashes = {(v["expected"], v["task"]): v["hash"] for v in init}
            for v in reads:
                if v["query"] != hashes[v["expected"], v["task"]] or v["block"] != block:
                    raise ValueError("Incorrect pilot or image in recovery data")
                medium = {k: v[k] for k in ("pc", "raw", "fused", "view") if k in v}
                items.append(
                    {
                        "arm": arm,
                        "block": block,
                        "task": v["task"],
                        "expected": v["expected"],
                        "query": v["query"],
                        "index_hat": v["index"],
                        **medium,
                    }
                )
    table = panel()["dev"]
    for v in collect(work, "pilotbind", "dev", "development"):
        src = table[v["position"]]
        items.append(
            {
                "arm": "v2_dev",
                "block": src["key"],
                "task": v["task"],
                "expected": src["issue"],
                "query": v["query"],
                **v["raw"],
            }
        )
    return {"items": items, "digest": digest(items)}


def rows(data):
    if digest(data["items"]) != data["digest"]:
        raise ValueError("Corrupt development digest")
    obs = {}
    for r in data["items"]:
        arm, block, task = r["arm"], r["block"], r["task"]
        if not (arm in {"v1", "v1_temporal", "v2_dev"} or arm in ARMS):
            raise ValueError("Unexpected arm")
        if (arm == "v2_dev") != (block in {"dev-00", "dev-01"}) or len(r["query"]) != 64:
            raise ValueError("Wrong development split")
        i = r["expected"]
        k = (arm, block, i, task)
        if k in obs:
            raise ValueError("Repeated development query")
        if arm.startswith("v1"):
            v, reason = r["verdict"], r["reason"]
        else:
            v, reason = decision(r)
        idx = r["index_hat"]
        if v == "W" and idx is None:
            raise ValueError("Authenticated without reading an index")
        obs[k] = {
            "arm": arm,
            "block": block,
            "task": task,
            "expected": i,
            "index_hat": idx,
            "query": r["query"],
            "correct": int(idx == i),
            "wrong": int(idx is not None and idx != i),
            "label": v,
            "reason": reason,
        }
    for block in block_names():
        indices = {k[2] for k in obs if k[:2] == ("v1", block)}
        if len(indices) != 4:
            raise ValueError("Unpaired original blocks")
        for idx in indices:
            for task in BENIGN:
                if (
                    obs["v1", block, idx, task]["query"]
                    != obs["v1_temporal", block, idx, task]["query"]
                ):
                    raise ValueError("The legacy pair must share its RGB image")
            for arm in ARMS:
                for task in QUERY:
                    if (arm, block, idx, task) not in obs:
                        raise ValueError("Incomplete candidate readout")
    for r in panel()["dev"]:
        for t in OBSERVATIONS:
            if ("v2_dev", r["key"], r["issue"], t) not in obs:
                raise ValueError("Incomplete held-out development group")
    if len(obs) != 96 * (len(BENIGN) * 2 + len(ARMS) * len(QUERY)) + 32 * len(OBSERVATIONS):
        raise ValueError("Unexpected number of development results")
    return list(obs.values())


def summary(data):
    groups = defaultdict(list)
    for v in rows(data):
        split = v["block"].split("-")[0]
        for part in ["dev"] if split == "dev" else [split, "both"]:
            groups[v["arm"], part, v["task"]].append(v)
            if v["task"] in BENIGN[1:]:
                groups[v["arm"], part, "edits"].append(v)
    for (arm, part, task), views in sorted(groups.items()):
        counts = Counter(v["label"] for v in views)
        yield {
            "arm": arm,
            "panel": part,
            "task": task,
            "n": len(views),
            "id_correct": sum(v["correct"] for v in views),
            "id_wrong": sum(v["wrong"] for v in views),
            **{v: counts[v] for v in "WFUN"},
            "accepted_wrong": sum(v["wrong"] and v["label"] == "W" for v in views),
        }


def table(data):
    records = list(summary(data))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=records[0], lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    return buf.getvalue()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--from-work", type=Path)
    args = cli.parse_args()
    source = args.evidence / "development.json.gz"
    if args.from_work:
        data = archive(args.from_work)
        rows(data)
        save_once(source, data)
    data = load(source)
    csvpath = args.evidence / "development.csv"
    content = table(data)
    if csvpath.exists():
        if csvpath.read_text(encoding="utf-8") != content:
            raise ValueError("Inconsistent development summary")
    else:
        csvpath.write_bytes(content.encode())
    print(len(data["items"]), data["digest"])


if __name__ == "__main__":
    main()
