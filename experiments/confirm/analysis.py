"""Per-source evidence for either paired selection or a preselected holdout."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np

from experiments.sd21.archive import require
from experiments.sd21.controls import DRAWS, audit
from experiments.sd21.protocol import EDITS, REPROMPT
from experiments.sd21.replay import VARIANTS, classify, coverage, states

from .run import CONDITIONS, REPLACEMENT

BINS = {
    "clean": ("clean",),
    "edits": EDITS,
    "regen06": ("regen06",),
    "reprompt": tuple(REPLACEMENT),
    **{name: tuple(k for k, v in REPLACEMENT.items() if v[0] == name) for name in REPROMPT},
    **{c: (c,) for c in EDITS},
}
REPEATS = 50000
SEED = 20261217
MEASURES = ("clean_W", "edits_W", "edits_F", "regen06_W", "reprompt_W", "reprompt_F", "source_W")


def vectors(scored):
    """Each component is an unconditional per-source fraction. One key covers four sources."""
    n = len(scored) // len(CONDITIONS)
    require(n > 0 and n % 4 == 0, "Incomplete source blocks")
    ids = [r["position"] for r in scored]
    require(ids == np.repeat(np.arange(n), len(CONDITIONS)).tolist(), "Unexpected source ordering")
    require(
        [r["condition"] for r in scored] == list(CONDITIONS) * n, "Missing or out-of-order condition"
    )
    values = np.array([r["integrated"] for r in scored]).reshape(n, len(CONDITIONS))
    output = []
    for key in MEASURES:
        period, letter = key.split("_")
        support = BINS["reprompt" if period == "source" else period]
        hits = values[:, [CONDITIONS.index(c) for c in support]] == letter
        output.append(np.any(hits, axis=1) if period == "source" else np.mean(hits, axis=1))
    return np.column_stack(output)


def compare(left, right):
    """Paired, resampling entire issuer keys with replacement, never individual edits."""
    require(left.shape == right.shape == (64, len(MEASURES)), "Expected all 16 paired keys")
    d = left - right
    block = d.reshape(16, 4, -1).mean(axis=1)
    indices = np.random.default_rng(SEED).integers(0, 16, size=(REPEATS, 16))
    intervals = np.quantile(block[indices].mean(axis=1), (0.025, 0.975), axis=0)
    return {
        name: {
            "difference": float(d[:, j].mean()),
            "interval": intervals[:, j].tolist(),
            "higher": int((d[:, j] > 0).sum()),
            "tied": int((d[:, j] == 0).sum()),
            "lower": int((d[:, j] < 0).sum()),
            "key_differences": block[:, j].tolist(),
        }
        for j, name in enumerate(MEASURES)
    }


def grouped_controls(rows, cal, policy, draws=DRAWS):
    """Pool the three prompts within each surrogate only when forming control columns."""
    normalized = [
        dict(
            r,
            group="test",
            condition=REPLACEMENT[r["condition"]][0]
            if r["condition"] in REPLACEMENT
            else r["condition"],
        )
        for r in rows
    ]
    d = audit([*cal, *normalized], policy, draws)
    keep = [i for i, c in enumerate(d["columns"]) if "/test/" in c]
    d["columns"] = [d["columns"][i].replace("/test/", "/") for i in keep]
    d["exposed"] = [d["exposed"][i] for i in keep]
    for kind in ("fixed", "random"):
        for x in d[kind].values():
            x["withdrawn"] = np.asarray(x["withdrawn"])[..., keep].tolist()
    return d


def evaluate(rows, policy):
    arm = "instance" if policy.instance_only else "main"
    nominal = replace(policy, content_z=0.0)
    scored = [classify(r, policy, nominal) for r in rows]
    by_source = vectors(scored)
    buckets = {k: [r for r in scored if r["condition"] in cond] for k, cond in BINS.items()}
    nonempty = {k: v for k, v in buckets.items() if v}
    stats = {k: states(v) for k, v in nonempty.items()}
    pilot_cases = [r for r in scored if r["condition"] == "clean"]
    primary = ("clean", "edits", "regen06", "reprompt", "reprompt_sd21", "reprompt_sd15")
    stages = {stage: {k: states(buckets[k], stage) for k in primary} for stage in VARIANTS}
    for step, tab in stages.items():
        tab["accepted_sources"] = len({r["position"] for r in buckets["reprompt"] if r[step] == "W"})
    descriptor = {k: v for k, v in policy.to_dict().items() if k != "center"}
    result = {
        **stats,
        "sources": len(pilot_cases),
        "accepted_sources": int(by_source[:, -1].sum()),
        "exposed_by_stage": stages,
        "wrong_key": sum(r["wrong_key_sign"] for r in pilot_cases),
        "wrong_index": sum(r["index"] is not None and not r["correct_index"] for r in scored),
        "unreadable": sum(r["status"] == "no_sign" for r in scored),
        "reasons": {k: dict(Counter(z["reason"] for z in buckets[k])) for k in primary},
        "score_coverage": {k: coverage(buckets[k], arm) for k in primary},
        "accepted_reprompts": [
            {k: r[k] for k in ("block", "uid", "condition", "correct_index")}
            for r in buckets["reprompt"]
            if r["integrated"] == "W"
        ],
        "geometry": {
            k: float(np.mean([r["audit"]["geometry"][k] for r in rows if r["condition"] == "clean"]))
            for k in ("energy", "global_cos", "low_cos")
        },
        "policy": descriptor,
    }
    require(result["accepted_sources"] == stages["integrated"]["accepted_sources"], "Wrong source risk")
    return result, scored, by_source
