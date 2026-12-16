"""Matched trajectory controls with a shared calibration-only leave-key-out rule."""

from __future__ import annotations

import numpy as np

from pilotbind.blind import Observation
from pilotbind.decision import decide, pilot_failure

from .archive import require
from .protocol import EDITS, REPROMPT, blocks

RANDOM_SEED = 20261216
DRAWS = 512
CONDITIONS = ("clean", "edits", "regen06", *REPROMPT)
GROUPS = ("test", "diagnostic")
STAGES = ("content", "content_pc")


def masks_for(rows, policy):
    """Columns select only the acceptances exposed to the trajectory veto."""
    entries, labels, stages, group, kinds = [], [], [], [], []
    keys = {block: j for j, (block, _) in enumerate(blocks("calibration"))}
    for row in rows:
        obs = Observation.parse(row["observation"])
        if obs.status != "decoded" or pilot_failure(obs.reading):
            continue
        entries.append(obs)
        labels.append(keys.get(row["block"], -1))
        stages.append(
            (
                decide(obs, policy, use_pc=False, use_path=False).accepted,
                decide(obs, policy, use_path=False).accepted,
            )
        )
        group.append(row["group"])
        kinds.append("edits" if row["condition"] in EDITS else row["condition"])
    labels = np.array(labels, dtype=int)
    stages, group, kinds = np.array(stages), np.array(group), np.array(kinds)
    columns, masks = [], []
    for j, stage in enumerate(STAGES):
        for g in GROUPS:
            for k in CONDITIONS:
                columns.append(f"{stage}/{g}/{k}")
                masks.append((group == g) & (kinds == k) & stages[:, j])
    return entries, labels, columns, np.array(masks).T.astype(int)


def unit_last(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    require(np.isfinite(norm).all() and np.min(norm) > 1e-10, "Degenerate control")
    return x / norm


def loo(directions, labels):
    """Directions have layout [draw, observation, band, flattened statistic]."""
    if directions.ndim != 4 or directions.shape[1] != len(labels) or directions.shape[2] != 4:
        raise ValueError("Inconsistent control dimensions")
    if set(labels[labels >= 0]) != {0, 1, 2}:
        raise ValueError("Missing calibration key")
    directions = unit_last(directions)
    calibration = labels >= 0
    limits = np.zeros(len(directions))
    for key in (0, 1, 2):
        other = calibration & (labels != key)
        center = unit_last(directions[:, other].mean(axis=1, keepdims=True))
        d = np.linalg.norm(directions[:, labels == key] - center, axis=(2, 3))
        limits = np.maximum(limits, d.max(axis=1))
    center = unit_last(directions[:, calibration].mean(axis=1, keepdims=True))
    distances = np.linalg.norm(directions - center, axis=(2, 3))
    return center[:, 0], limits, distances


def projections(draws=DRAWS):
    """Haar orthogonal bases on time. The first and first three axes are nested."""
    z = np.random.default_rng(RANDOM_SEED).standard_normal((draws, 4, 4))
    q, r = np.linalg.qr(z)
    signs = np.where(np.diagonal(r, axis1=-2, axis2=-1) < 0.0, -1.0, 1.0)
    axes = (q * signs[:, None, :]).transpose(0, 2, 1)
    early = axes[:, :1].copy()
    early[:, :, -1] = 0.0
    return {"one": axes[:, :1], "three": axes[:, :3], "early": unit_last(early)}


def withdrawals(tensor, labels, masks):
    center, limits, d = loo(tensor, labels)
    lost = d > limits[:, None]
    return center, limits, lost.astype(int) @ masks


def audit(rows, policy, draws=DRAWS):
    entries, labels, columns, masks = masks_for(rows, policy)
    raw = np.array([obs.path.transfer for obs in entries]).reshape(-1, 4, 4, 16)
    residual = np.array([obs.path.residual for obs in entries]).reshape(-1, 4, 3, 16)
    fixed = {
        "transfer": raw,
        "endpoint": raw[:, :, -1:],
        "orthogonal": residual,
        "gram": raw @ raw.swapaxes(-2, -1),
        "orthogonal_gram": residual @ residual.swapaxes(-2, -1),
    }
    report = {
        "columns": columns,
        "exposed": masks.sum(axis=0).tolist(),
        "calibration_count": int(np.sum(labels >= 0)),
        "fixed": {},
        "random": {},
    }
    for name, value in fixed.items():
        f = value.reshape(1, len(entries), 4, -1)
        center, limit, counts = withdrawals(f, labels, masks)
        report["fixed"][name] = {
            "dimensions_per_band": int(f.shape[-1]),
            "limit": float(limit[0]),
            "withdrawn": counts[0].tolist(),
        }
        if name == "transfer":
            require(abs(policy.distance_max - limit[0]) < 1e-12, "Inconsistent path limit")
            require(
                np.allclose(policy.center, center.ravel(), rtol=0.0, atol=1e-12), "Changed path center"
            )
            for j, use_pc in enumerate((False, True)):
                affected = np.array(
                    [decide(x, policy, use_pc=use_pc).reason == "trajectory_outlier" for x in entries]
                )
                part = slice(j * len(columns) // 2, (j + 1) * len(columns) // 2)
                require(
                    np.array_equal(affected @ masks[:, part], counts[0, part]),
                    "Control and deployed trajectory decisions differ",
                )
    for name, axes in projections(draws).items():
        results = []
        for i in range(0, len(axes), 8):
            cut = axes[i : i + 8]
            projected = np.einsum("dat,nbtc->dnbac", cut, raw, optimize=True)
            _, _, count = withdrawals(projected.reshape(len(cut), len(entries), 4, -1), labels, masks)
            results.extend(count.tolist())
        report["random"][name] = {"dimensions_per_band": axes.shape[1] * 16, "withdrawn": results}
    return report
