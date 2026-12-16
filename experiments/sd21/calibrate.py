"""Fit readout thresholds using only the dedicated benign calibration cohort."""

import math
from dataclasses import replace

import numpy as np
from scipy.special import ndtri

from pilotbind.blind import Observation
from pilotbind.decision import (
    VERSION,
    Policy,
    content_thresholds,
    path_distance,
    pilot_failure,
    shortfalls,
)
from pilotbind.trajectory import normalize

from .protocol import ARMS, CAL, blocks, digest, source_table

# Direct mismatched descriptor floors, frozen on an independent 20-image pilot.
# These are operating points, not quantile guarantees on noisy blind scores.
SSCD_MIN = 0.21523417890841479
PHYS_MIN = 0.3159766002348402


def cutoff(scores, retain):
    if not scores or not all(math.isfinite(x) for x in scores):
        raise ValueError("Missing or invalid calibration score")
    return float(sorted(scores, reverse=True)[math.ceil(retain * len(scores)) - 1])


def direction_fit(directions, labels):
    """Leave the whole key block out for calibration of path distances."""
    directions = np.asarray(directions)
    labels = np.asarray(labels)
    if len(set(labels)) != 3:
        raise ValueError("Need all three calibration keys")
    limit = 0.0
    for label in sorted(set(labels)):
        other = normalize(directions[labels != label].mean(axis=0))
        limit = max(limit, max(path_distance(x, other) for x in directions[labels == label]))
    center = normalize(directions.mean(axis=0)).ravel()
    return tuple(center.tolist()), limit


def fit(rows: list[dict], arm: str, *, escalation: bool = True) -> Policy:
    if arm not in ARMS:
        raise ValueError("Unknown carrier")
    sources = source_table()["calibration"]
    allowed = {(k, sources[i]["uid"], c) for k, idx in blocks("calibration") for i in idx for c in CAL}
    actual = {(r["block"], r["uid"], r["condition"]) for r in rows}
    if (
        actual != allowed
        or len(rows) != len(allowed)
        or any(r["group"] != "calibration" or r["arm"] != arm for r in rows)
    ):
        raise ValueError("Calibration must contain exactly the registered benign rows")
    records = sorted(rows, key=lambda r: (r["block"], r["uid"], r["condition"]))
    only = arm == "instance"
    clean, edits, paths, labels, pc, readings = [], [], [], [], [], []
    for r in records:
        x = Observation.parse(r["observation"])
        if x.status != "decoded":
            continue
        if x.reading.instance_only != only:
            raise ValueError("Wrong descriptor set")
        if pilot_failure(x.reading):
            continue
        readings.append(x.reading)
        paths.append(x.path.direction())
        labels.append(r["block"])
        pc.append(x.pc)
        s = x.reading.scores
        if not only and (s["sscd"] < SSCD_MIN or s["phys_lf"] < PHYS_MIN):
            continue
        (clean if r["condition"] == "clean" else edits).append(s["pooled"])
    if len(clean) < 12 or len(edits) < 36:
        raise ValueError("Too few eligible calibration images")
    tau = min(cutoff(clean, 0.95), cutoff(edits, 0.90))
    center, dist = direction_fit(paths, labels)
    # Maxima are deliberately conservative for this small, clustered benign cohort.
    policy = Policy(
        VERSION,
        only,
        tau,
        SSCD_MIN if not only else tau,
        PHYS_MIN if not only else -1.0,
        max(x["cos"] for x in pc),
        max(x["bits"] for x in pc),
        center,
        dist,
        digest(
            [{k: r[k] for k in ("block", "uid", "arm", "condition", "observation")} for r in records]
        ),
    )
    if not escalation:
        return policy
    nominal = float(ndtri(1.0 - 0.025 / len(content_thresholds(policy))))
    envelope = max(max(shortfalls(r, policy).values()) for r in readings)
    return replace(policy, content_z=max(envelope, nominal))
