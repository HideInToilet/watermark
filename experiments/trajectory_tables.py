"""Audit the number of existing acceptances withdrawn by each trajectory statistic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .confirm.diagnostics import BUCKETS, STATS
from .decision_tables import EVIDENCE, LABELS
from .sd21.archive import HOME, require
from .sd21.controls import CONDITIONS, DRAWS, STAGES
from .sd21.replay import as_csv, publish

NAMES = {
    "endpoint": "Endpoint",
    "transfer": "Four times",
    "orthogonal": "Orthogonal residual",
    "gram": "Time Gram",
    "orthogonal_gram": "Residual Gram",
    "one": "Random axis",
    "early": "Random early axis",
    "three": "Random three axes",
    "dense_time": "Dense time projection",
    "template_rotation": "Template rotation",
}


def combine(value, columns, stage):
    """Pool surrogate counts within a draw before taking any summary statistic."""
    expected = [f"{s}/{k}" for s in STAGES for k in CONDITIONS]
    require(columns == expected, "Unexpected trajectory columns")
    data = np.asarray(value)
    require(data.shape[-1] == len(columns), "Missing trajectory measurements")
    subset = data[..., [columns.index(f"{stage}/{key}") for key in CONDITIONS]]
    return np.concatenate([subset[..., :3], subset[..., 3:].sum(axis=-1, keepdims=True)], axis=-1)


def summarize(test, sample, exposed):
    draws = 1 if test in STATS else DRAWS
    sample = np.atleast_2d(sample)
    exposed = np.asarray(exposed)
    require(
        exposed.shape == (4,)
        and sample.shape == (draws, 4)
        and np.issubdtype(sample.dtype, np.integer)
        and np.all((0 <= sample) & (sample <= exposed)),
        "Withdrawals must be a subset of exposed acceptances in every draw",
    )
    for j, key in enumerate(BUCKETS):
        values = sample[:, j]
        yield {
            "test": test,
            "condition": key,
            "exposed": int(exposed[j]),
            "draws": draws,
            "positive_draws": int(np.count_nonzero(values)),
            "minimum": int(values.min()),
            "median": float(np.median(values)),
            "maximum": int(values.max()),
        }


def panel_rows(path, profile, metrics, audit, extra):
    stages = metrics["exposed_by_stage"]
    for stage in STAGES:
        exposure = combine(audit["exposed"], audit["columns"], stage)
        require(
            exposure.tolist() == [stages[stage][k]["W"] for k in BUCKETS],
            "Trajectory denominators do not match the previous verifier stage",
        )
        results = {}
        for kind in ("fixed", "random"):
            for test, data in audit[kind].items():
                results[test] = combine(data["withdrawn"], audit["columns"], stage)
        target = stages["integrated" if stage == "content_pc" else "content_path"]
        require(
            (exposure - results["transfer"]).tolist() == [target[k]["W"] for k in BUCKETS],
            "Deployed path does not explain the observed change",
        )
        if stage == "content_pc":
            require(extra["exposed"] == exposure.tolist(), "Inconsistent auxiliary denominators")
            results.update(extra["random"])
            require(set(results) == set(NAMES), "Incomplete trajectory comparison")
        for test, sample in results.items():
            for row in summarize(test, sample, exposure):
                yield {"panel": path.name, "profile": profile, "stage": stage, **row}


def read_panel(path):
    def load(name):
        return json.loads((path / f"{name}.json").read_bytes())

    data = load("summary")
    controls = load("controls")
    diagnostics = load("diagnostics")
    require(
        tuple(diagnostics["columns"]) == BUCKETS and controls["draws"] == diagnostics["draws"] == DRAWS,
        "Incompatible projection study",
    )
    profiles = data.get("profiles", {data["chosen"]: data.get("method")})
    audit = controls.get("profiles", {data["chosen"]: controls.get("method")})
    rows = []
    for profile, metrics in profiles.items():
        extra = diagnostics["profiles"][profile]
        rows.extend(panel_rows(path, profile, metrics, audit[profile], extra))
    return data["chosen"], rows


def latex(rows, profile):
    records = {
        (r["test"], r["condition"]): r
        for r in rows
        if r["panel"] == "holdout" and r["stage"] == "content_pc" and r["profile"] == profile
    }
    require(len(records) == len(NAMES) * 4, "Incomplete table")
    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\caption{Held-out acceptances withdrawn after content and purification checks ("
        + LABELS[profile]
        + r"). Fixed statistics give counts. Random controls give the median [minimum, maximum] "
        + r"over 512 draws. A dash indicates no eligible query.}",
        r"\begin{tabular}{lrrrr}",
        r"\hline",
        r"Statistic & Clean & Edits & Regeneration & Reprompt \\",
        "Eligible & " + " & ".join(str(records["transfer", k]["exposed"]) for k in BUCKETS) + r" \\",
        r"\hline",
    ]
    for test, title in NAMES.items():
        if test == "one":
            lines.append(r"\hline")
        cells = [title]
        for k in BUCKETS:
            d = records[test, k]
            if d["exposed"] == 0:
                cells.append("---")
            elif d["draws"] == 1:
                cells.append(str(d["minimum"]))
            else:
                cells.append(f"{d['median']:g} [{d['minimum']}, {d['maximum']}]")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table*}"])
    return ("\n".join(lines) + "\n").encode()


def compute(root=EVIDENCE):
    chosen, first = read_panel(root / "selection")
    fixed, second = read_panel(root / "holdout")
    require(chosen == fixed and chosen in LABELS, "Held-out policy changed")
    return {"trajectory.csv": as_csv(first + second), "trajectory.tex": latex(second, fixed)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=HOME / "figures")
    args = parser.parse_args()
    publish(compute(), args.out, args.check)


if __name__ == "__main__":
    main()
