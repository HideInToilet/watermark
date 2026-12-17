"""Replay the matched development dry run separately from the registered test."""

from __future__ import annotations

import argparse
import csv
import io
from collections import Counter, defaultdict
from pathlib import Path

from experiments.sd21.protocol import digest

from .controls import BATCH
from .inputs import PANEL_SHA, panel
from .suite import (
    ATTACKS,
    EDITS,
    FAMILY,
    HANDLERS,
    can_identify,
    can_report,
    family,
    load,
    name,
    save_once,
    validate_record,
)

METHODS = (
    *HANDLERS["pilot"],
    *(m for m in HANDLERS["sembind"] if m.endswith("_s")),
    *HANDLERS["seal"],
    *HANDLERS["tripwire"],
)


def archive(work, count):
    batches = [
        load(name(work, "dev", method, first)) for method in METHODS for first in range(0, count, BATCH)
    ]
    return {"panel": PANEL_SHA, "n": count, "batches": batches, "digest": digest(batches)}


def records(data):
    n = data["n"]
    if n not in (4, 32) or data["panel"] != PANEL_SHA or data["digest"] != digest(data["batches"]):
        raise ValueError("Invalid development study")
    expected = [(m, first) for m in METHODS for first in range(0, n, BATCH)]
    if [(r["method"], r["first"]) for r in data["batches"]] != expected:
        raise ValueError("Incomplete development comparison")
    table = panel()["dev"]
    for b in data["batches"]:
        m, f = b["method"], b["first"]
        rows = validate_record(b, m, table[f : f + BATCH], "development")
        issued = b["runtime"]["clean"]["generate"]
        if not 0 < issued < 3600:
            raise ValueError("Missing issuance cost")
        for r in rows:
            i = r["position"]
            label = family(m).classify(m, r["raw"])
            if label not in ("W", "F", "N", "U"):
                raise ValueError("Invalid classification")
            yield {
                "method": m,
                "task": r["task"],
                "pass": label == "W",
                "report": label == "F",
                "id_correct": can_identify(m) and r["raw"].get("index_hat") == table[i]["issue"],
                "cost": issued / BATCH,
            }


def summarize(data):
    n = data["n"]
    groups = defaultdict(list)
    for r in records(data):
        groups[r["method"]].append(r)
    for m, views in groups.items():
        wins = Counter(r["task"] for r in views if r["pass"])
        attacks = [r for r in views if r["task"] in ATTACKS]
        edits = [r for r in views if r["task"] in EDITS]
        yield {
            "method": m,
            "family": FAMILY[m],
            "sources": n,
            "clean_pass": wins["clean"],
            **{s + "_pass": wins[s] for s in EDITS},
            "edits_pass": sum(r["pass"] for r in edits),
            "edits_n": len(edits),
            "edits_verified_correct": (
                sum(r["pass"] and r["id_correct"] for r in edits) if can_identify(m) else None
            ),
            **{s + "_pass": wins[s] for s in ATTACKS},
            "rewrites_pass": sum(r["pass"] for r in attacks),
            "rewrites_F": sum(r["report"] for r in attacks) if can_report(m) else None,
            "rewrites_n": len(attacks),
            "wrong_key_pass": wins["wrong_key"] if m != "seal42" else None,
            "issue_seconds": round(sum(r["cost"] for r in views if r["task"] == "clean") / n, 5),
        }


def csv_text(data):
    rows = list(summarize(data))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--from-work", type=Path)
    p.add_argument("--n", type=int, choices=(4, 32), required=True)
    args = p.parse_args()
    prefix = args.directory / f"dev{args.n}"
    file = prefix.with_suffix(".json.gz")
    if args.from_work:
        data = archive(args.from_work, args.n)
        content = csv_text(data)
        save_once(file, data)
    data = load(file)
    if data["n"] != args.n:
        raise ValueError("Different source count")
    content = csv_text(data)
    dest = prefix.with_suffix(".csv")
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(content.encode())
    if dest.read_text(encoding="utf-8") != content:
        raise ValueError("Changed development summary")
    print("verified", args.n, len(METHODS), data["digest"])


if __name__ == "__main__":
    main()
