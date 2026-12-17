"""Summarize only pilot data when choosing a verification budget."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from experiments.frontier.inputs import panel
from experiments.frontier.suite import ATTACKS, BENIGN, QUERY, load
from pilotbind.lite.codec import decision
from pilotbind.recovery.verified import agreement

from .develop import OPTIONS, stamp
from .engine import CONDITIONS, score_file, validate


def aggregate(method, variant, rows, batches):
    yes = {t: set() for t in CONDITIONS}
    reasons = Counter()
    margins = defaultdict(list)
    errors = {}
    views = Counter()
    issue = []
    verify = []
    clean_verify = []
    wrong_id = 0
    peak = 0
    for data in batches:
        times = data["runtime"]
        issue.append(times["clean"]["render"] / 4)
        verify.extend(times[t]["verify"] / 4 for t in QUERY)
        clean_verify.append(times["clean"]["verify"] / 4)
        peak = max(peak, times["clean"]["issue_peak"])
        for s in data["scores"]:
            pos, t, raw = s["position"], s["task"], s["raw"]
            status, reason = decision(raw, guard=variant.guard, accept=variant.accept)
            group = "edits" if t in BENIGN[1:] else "attack" if t in ATTACKS else t
            if status == "W":
                yes[t].add(pos)
                if raw["index_hat"] != rows[pos]["issue"]:
                    wrong_id += 1
            if (status == "W") != (t in BENIGN):
                reasons[reason] += 1
                errors[(pos, t)] = reason
            if t in BENIGN:
                views[raw.get("view", "none")] += 1
            margins[group].append(agreement(raw["fused"]) if raw.get("fused") else -1.0)
    if not issue:
        return None
    good = set.intersection(*(yes[t] for t in BENIGN))
    risky = set.union(*(yes[t] for t in ATTACKS))

    def summary(name, q):
        return np.round(np.quantile(margins[name], q), 3).tolist()

    return {
        "variant": method,
        "n": len(issue) * 4,
        "all_safe": len(good - risky),
        "pass": [len(yes[t]) for t in CONDITIONS],
        "benign6": len(good),
        "edits": sum(len(yes[t]) for t in BENIGN[1:]),
        "leaked_sources": len(risky),
        "wrong_id": wrong_id,
        "reasons": dict(reasons),
        "clean": summary("clean", [0, 0.05, 0.5]),
        "edits_q": summary("edits", [0, 0.05, 0.5]),
        "attacks_q": summary("attack", [0.5, 0.95, 1]),
        "issue": round(median(issue), 3),
        "verify": round(median(verify), 3),
        "verify_clean": round(median(clean_verify), 3),
        "peak": round(peak / 2**30, 2),
        "views": dict(views),
        "errors": sorted((i, t, r) for (i, t), r in errors.items()),
    }


def summary(work, part, method, variant, *, count=None):
    if part == "dev":
        rows = panel()["dev"]
    elif part == "tune":
        from .panel import public

        rows = public()["tune"]
    else:
        raise ValueError("Use development samples only")
    key = stamp(method, variant)
    if count is not None and (count % 4 or not 0 < count <= len(rows)):
        raise ValueError("Use a multiple of four")
    batches = []
    for i in range(0, count or len(rows), 4):
        path = score_file(work / part, method, i)
        if path.exists():
            batches.append(validate(load(path), method, variant, rows[i : i + 4], key))
        elif count is not None:
            raise ValueError("Missing development batch")
    return aggregate(method, variant, rows, batches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("--part", choices=("dev", "tune"), default="dev")
    parser.add_argument("--count", type=int)
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--methods", nargs="+", choices=OPTIONS)
    args = parser.parse_args()
    print("name n all_safe", *CONDITIONS, "edits risky bad_id ISSUE VERIFY CLEAN_V GPU_GiB")
    for m in args.methods or OPTIONS:
        if args.methods is None and not (args.work / args.part / "scores" / m).is_dir():
            continue
        data = summary(args.work, args.part, m, OPTIONS[m], count=args.count)
        if data:
            print(
                m,
                data["n"],
                data["all_safe"],
                *data["pass"],
                *(
                    data[k]
                    for k in (
                        "edits",
                        "leaked_sources",
                        "wrong_id",
                        "issue",
                        "verify",
                        "verify_clean",
                        "peak",
                    )
                ),
            )
            print("  ", data["clean"], data["edits_q"], data["attacks_q"], data["reasons"])
            if args.details:
                print(data["views"], data["errors"])


if __name__ == "__main__":
    main()
