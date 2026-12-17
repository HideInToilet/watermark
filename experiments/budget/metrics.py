"""Reduce a complete paired panel to per-source endpoints and independent negative counts."""

from __future__ import annotations

import numpy as np

from experiments.frontier.suite import ATTACKS, EDITS, can_identify, family
from pilotbind.lite.codec import decision

from .engine import CONDITIONS
from .protocol import ARMS, CANDIDATE, PRIMARY, arm, protocol

MODES = ("matched", "native")
LOWER = {"wrong_key", *ATTACKS, "rewrites", "any_rewrite", "unmarked"}
SCALES = {
    **dict.fromkeys(CONDITIONS, 1),
    PRIMARY: 1,
    "edits": len(EDITS),
    "benign_all": 1,
    "rewrites": len(ATTACKS),
    "any_rewrite": 1,
    "unmarked": 1,
}


def validate_labels(rows, method, raw, mode):
    if method not in ARMS or mode not in MODES:
        raise ValueError("Unknown arm or operating point")
    if method == CANDIDATE:
        variant = arm(method)[1]

        def classify(r):
            return decision(r, guard=variant.guard, accept=variant.accept)[0]

        identify = True
    else:
        point = protocol()["reference_points"][method][mode]
        module = family(method)

        def classify(r):
            return module.classify(method, r, point)

        identify = can_identify(method)
    tags = {}
    for s in raw:
        i, t = s["position"], s["task"]
        if not 0 <= i < len(rows) or rows[i]["position"] != i or (i, t) in tags:
            raise ValueError("Repeated or invalid observation")
        rec = s["raw"]
        label = classify(rec)
        if label not in {"W", "F", "U", "N"}:
            raise ValueError("Unrecognized decision")
        same = None
        if identify and t not in {"unmarked", "wrong_key"}:
            if label == "W" and rec["index_hat"] is None:
                raise ValueError("Missing authenticating number")
            same = int(rec["index_hat"] == rows[i]["issue"])
        tags[i, t] = (label, same)
    return tags


def count_endpoints(values):
    if set(values) != set(CONDITIONS):
        raise ValueError("Expected all signed conditions")
    n = len(values["clean"])
    if any(
        x.shape != (n,) or x.dtype.kind not in "iu" or not np.isin(x, [0, 1]).all()
        for x in values.values()
    ):
        raise ValueError("Invalid paired decisions")
    edits = sum(values[t] for t in EDITS)
    risk = sum(values[t] for t in ATTACKS)
    good = values["clean"] * (edits == len(EDITS))
    return {
        **values,
        "edits": edits,
        "benign_all": good,
        "rewrites": risk,
        "any_rewrite": (risk > 0).astype(int),
        PRIMARY: good * (risk == 0),
    }


def labels(rows, method, records, mode, *, null=False):
    tags = validate_labels(rows, method, [r for group in records for r in group["scores"]], mode)
    tasks = ("unmarked",) if null else CONDITIONS
    if set(tags) != {(i, t) for i in range(len(rows)) for t in tasks}:
        raise ValueError("Incomplete comparison")
    hit = {t: np.array([int(tags[i, t][0] == "W") for i in range(len(rows))]) for t in tasks}
    return tags, hit if null else count_endpoints(hit)
