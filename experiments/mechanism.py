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
from .sd21.replay import as_csv, publish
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
        yield {"test": test, **joint(values, exposure, cost)}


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


def compute(root=EVIDENCE):
    method = Policy.load(root / "selection/policy.json")
    gates = content_thresholds(method)
    comparisons, cases = [], []
    selection = json.loads((root / "selection/summary.json").read_bytes())
    chosen = selection["chosen"]
    for panel in ("selection", "holdout"):
        path = root / panel
        summary = json.loads((path / "summary.json").read_bytes())
        controls = json.loads((path / "controls.json").read_bytes())
        extra = json.loads((path / "diagnostics.json").read_bytes())["profiles"][chosen]
        require(chosen == summary["chosen"], "Inconsistent selected method")
        audit = controls["profiles"][chosen] if panel == "selection" else controls["method"]
        comparisons.extend({"panel": panel, **r} for r in compare(audit, extra))
        with (path / "queries.csv").open(encoding="utf8", newline="") as stream:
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
        if missed:
            bound = extra["monotone"]
            limits = bound["per_miss_lower_bounds"] if bound else [None] * len(missed)
            for row, cost in zip(missed, limits, strict=True):
                cases.append({"panel": panel, **explain(row, gates), "minimum_benign_loss": cost})
    outputs = {"projection_cost.csv": as_csv(comparisons)}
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
