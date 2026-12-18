"""Paired descriptive comparison of two short preview schedules with a common verifier."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.frontier.inference import interval, paired
from experiments.frontier.report import canonical, encode
from experiments.frontier.suite import ATTACKS, QUERY, load
from experiments.sd21.protocol import digest, hash_bytes

from . import archive, engine, metrics, preview, quality, report
from .panel import public
from .preview import CONTROL
from .protocol import CANDIDATE, arm

METHODS = (CANDIDATE, CONTROL)


def per_batch(method, records, devices):
    for rec in records:
        timing = rec["runtime"]
        yield {
            "method": method,
            "first": rec["first"],
            "card": devices[rec["device"]["gpu"]],
            "issue_s": timing["clean"]["render"] / 4,
            **{t + "_s": timing[t]["verify"] / 4 for t in QUERY},
        }


def copair(keys, cards, main, other):
    if [r["first"] for r in main] != list(range(0, 500, 4)) or len(other) != len(main):
        raise ValueError("Incomplete primary schedule")
    for a, b in zip(main, other, strict=True):
        if (
            a["first"] != b["first"]
            or a["device"]["gpu"] != b["device"]["gpu"]
            or a["device"]["gpu"] not in cards
        ):
            raise ValueError("Unpaired preview schedules")
        i = a["first"]
        if len(set(keys[i : i + 4])) != 1:
            raise ValueError("Mixed key block in one batch")


def result(work, main):
    stamp, alternative = preview.definition()
    original = arm(CANDIDATE)[1]
    preview.require_common_reader(original, alternative)
    variants = {CANDIDATE: original, CONTROL: alternative}
    batches = [load(engine.score_file(work / "test", CONTROL, first)) for first in range(0, 500, 4)]
    evidence = [load(quality.file(work, CONTROL, i)) for i in range(0, 500, 4)]
    signed = archive.check_batches(CONTROL, "test", batches, stamp, alternative)
    archive.alignment(CONTROL, evidence, signed)
    data = {
        CANDIDATE: main[CANDIDATE],
        CONTROL: {"test": batches, "quality": evidence},
    }
    devices = archive.devices(main, primary=True)
    rows = public()["test"]
    keys = np.array([r["key"] for r in rows])
    copair(keys, devices, main[CANDIDATE]["test"], batches)
    times, ledger, scores = [], [], []
    stats = {}
    vectors = {}
    quality_values = {}
    for m in METHODS:
        records = data[m]["test"]
        timings = report.signed_times(m, records, variant=variants[m])
        times.extend(per_batch(m, records, devices))
        # The paired schedules have the exact same authentication function and secret domains.
        tags, counts = metrics.labels(rows, CANDIDATE, records, "matched")
        vectors[m] = counts
        ledger.extend(report.decisions(m, "matched", tags, rows, null=False))
        clean = []
        for block in data[m]["quality"]:
            for entry in block["points"]:
                if entry["task"] == "clean":
                    clean.append(entry["source"])
                    scores.append(
                        {"method": m, "position": entry["position"], "alignment": entry["source"]}
                    )
        if len(clean) != len(rows):
            raise ValueError("Missing CLIP observations")
        quality_values[m] = np.asarray(clean)
        stats[m] = {
            "timings": timings,
            "solver_steps": list(variants[m].recipe.previews),
            "accepted_bad_id": sum(
                x == "W" and ok != 1 for (i, t), (x, ok) in tags.items() if t in QUERY
            ),
            "rewrite_alerts": sum(t in ATTACKS and x == "F" for (i, t), (x, _) in tags.items()),
            "metrics": {k: report.estimates(v, keys, metrics.SCALES[k]) for k, v in counts.items()},
            "alignment": mean(clean),
        }
    paired_rates = {
        k: paired(
            vectors[CANDIDATE][k],
            vectors[CONTROL][k],
            keys,
            metrics.SCALES[k],
            lower=k in metrics.LOWER,
        )
        for k in vectors[CANDIDATE]
    }
    diff = quality_values[CANDIDATE] - quality_values[CONTROL]
    summary = {
        "primary_evidence": archive.index(main)["digest"],
        "control": stamp,
        "control_evidence": digest({"batches": batches, "alignment": evidence}),
        "common_reader_and_negative_results": True,
        "comparison": "descriptive",
        "methods": stats,
        "primary_advantage": paired_rates,
        "primary_minus_control_alignment": {
            "mean": float(diff.mean()),
            "interval": list(interval(diff, keys)),
        },
        "costs": report.paired_costs(times, METHODS, CANDIDATE),
    }
    products = {
        "preview_decisions.csv": encode(ledger),
        "preview_batches.csv": encode(times),
        "preview_clip.csv": encode(scores),
    }
    summary["hashes"] = {k: hash_bytes(v) for k, v in products.items()}
    products["preview.json"] = canonical(summary)
    return products, summary


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    products, summary = result(args.work, archive.read(args.folder, primary=True))
    if not args.verify:
        args.out.mkdir(parents=True, exist_ok=True)
    for name, data in products.items():
        path = args.out / name
        if not args.verify and not path.exists():
            with path.open("xb") as handle:
                handle.write(data)
        if path.read_bytes() != data:
            raise ValueError("Changed paired preview results")
    print("verified", digest(summary), summary["primary_advantage"]["all_safe"])


if __name__ == "__main__":
    main()
