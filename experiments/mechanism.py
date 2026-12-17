"""Explain aggregate errors using only post-decision labels and archived control draws."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from pilotbind.decision import Policy, content_thresholds

from .decision_tables import EVIDENCE
from .sd21.archive import HOME, require
from .sd21.controls import DRAWS
from .sd21.protocol import hash_bytes
from .sd21.replay import as_csv, as_json, publish
from .trajectory_tables import combine


def joint(projections, exposure, deployed_loss):
    """A projection is one paired draw across all queries, including both surrogates."""
    sample = np.asarray(projections)
    require(
        sample.shape == (DRAWS, 4)
        and np.issubdtype(sample.dtype, np.integer)
        and np.all((sample >= 0) & (sample <= np.array(exposure))),
        "Inconsistent projection withdrawals",
    )
    cost = sample[:, :3].sum(axis=1)
    gain = sample[:, 3]
    detected = gain > 0
    return {
        "draws": DRAWS,
        "eligible_benign": sum(exposure[:3]),
        "eligible_reprompt": exposure[3],
        "deployed_benign_loss": deployed_loss,
        "any": int(detected.sum()),
        "all": int((gain == exposure[3]).sum()) if exposure[3] else None,
        "maximum": int(gain.max()),
        "any_with_zero_loss": int(((cost == 0) & detected).sum()),
        "any_within_deployed_loss": int(((cost <= deployed_loss) & detected).sum()),
        "median_loss_given_any": float(np.median(cost[detected])) if detected.any() else None,
    }


def compare(audit, extra):
    columns = audit["columns"]

    def pool(raw):
        return combine(raw, columns, "content_pc")

    exposure = pool(audit["exposed"]).tolist()
    require(extra["exposed"] == exposure, "Incompatible projection denominators")
    cost = int(pool(audit["fixed"]["transfer"]["withdrawn"])[:3].sum())
    samples = {k: pool(r["withdrawn"]) for k, r in audit["random"].items()}
    samples.update(extra["random"])
    for test, values in sorted(samples.items()):
        summary = {"test": test, **joint(values, exposure, cost)}
        sample = np.asarray(values)
        detected = sample[:, 3] > 0
        burdens = sample[detected, :3].sum(axis=1)
        histogram = np.bincount(burdens, minlength=1)
        require(int(histogram.sum()) == summary["any"], "Unmatched cost counts")
        yield summary, histogram.tolist()


def explain(row, thresholds):
    """Compare stored blind scores and draft-query cosines at identical content cutoffs."""
    test = {}
    outside = []
    for key, floor in thresholds.items():
        estimate, reference = (float(row[f"{prefix}_{key}"]) for prefix in ("score", "label"))
        require(
            np.isfinite([estimate, reference, floor]).all() and estimate >= floor,
            "A reported accepted Reprompt did not clear the content floor",
        )
        if reference < floor:
            outside.append(key)
        for label, value in (("blind", estimate), ("reference", reference), ("floor", floor)):
            test[f"{key}_{label}"] = f"{value:.8f}"
    return {
        **{k: row[k] for k in ("uid", "condition", "correct_index")},
        "reference_passes_floors": not outside,
        "reference_below": "+".join(outside),
        **test,
        "trajectory_distance": f"{float(row['distance']):.8f}",
    }


def panel_data(path, chosen, gates):
    panel = path.name
    hashes = {}

    def verified(filename):
        raw = (path / filename).read_bytes().replace(b"\r\n", b"\n")
        hashes[filename] = hash_bytes(raw)
        return json.loads(raw)

    summary = verified("summary.json")
    controls = verified("controls.json")
    extra = verified("diagnostics.json")["profiles"][chosen]
    require(chosen == summary["chosen"], "Inconsistent selected method")
    audit = controls["profiles"][chosen] if panel == "selection" else controls["method"]
    comparisons, histograms, cases = [], {}, []
    for item, hist in compare(audit, extra):
        comparisons.append({"panel": panel, **item})
        histograms[item["test"]] = hist
    records = path / "queries.csv"
    hashes[records.name] = hash_bytes(records.read_bytes().replace(b"\r\n", b"\n"))
    with records.open(encoding="utf8", newline="") as stream:
        missed = [
            r
            for r in csv.DictReader(stream)
            if r.get("profile", chosen) == chosen
            and r["condition"].startswith("reprompt_")
            and r["integrated"] == "W"
        ]
    require(
        [(r["uid"], r["condition"]) for r in missed]
        == [(str(r["uid"]), r["condition"]) for r in extra["misses"]],
        "Inconsistent Reprompt identities or order",
    )
    bound = extra["monotone"]
    limits = bound["per_miss_lower_bounds"] if bound else [None] * len(missed)
    for row, cost in zip(missed, limits, strict=True):
        cases.append({"panel": panel, **explain(row, gates), "minimum_benign_loss": cost})
    return {
        "profile": chosen,
        "panel": panel,
        "sources_sha256": hashes,
        "accepted_benign": extra["accepted_benign"],
        "minimum_joint_loss": bound["min_lost_if_all_rejected"] if bound else None,
        "cases": cases,
        "random": comparisons,
        "loss_counts_given_detection": histograms,
    }


def compute(root=EVIDENCE):
    method = Policy.load(root / "selection/policy.json")
    selection = json.loads((root / "selection/summary.json").read_bytes())
    panels = [
        panel_data(root / panel, selection["chosen"], content_thresholds(method))
        for panel in ("selection", "holdout")
    ]
    cases = [row for panel in panels for row in panel["cases"]]
    comparisons = [row for panel in panels for row in panel["random"]]
    outputs = {"projection_cost.csv": as_csv(comparisons), "mechanism.json": as_json(panels[0])}
    if cases:
        outputs["accepted_reprompts.csv"] = as_csv(cases)
    return outputs


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--out", type=Path, default=HOME / "figures")
    args = cli.parse_args()
    publish(compute(), args.out, args.check)


if __name__ == "__main__":
    main()
