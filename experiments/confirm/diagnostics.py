"""Descriptive limits of monotone distance vetoes and full-dimensional random controls."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from experiments.sd21.archive import HOME, calibration, require
from experiments.sd21.controls import DRAWS, loo
from experiments.sd21.protocol import blocks
from experiments.sd21.replay import publish
from pilotbind.blind import Observation
from pilotbind.decision import decide, pilot_failure

from .analysis import BINS
from .replay import DEST as SELECTION
from .replay import load_panel, packed
from .selection import profiles

SEED = 2026121701
STATS = ("endpoint", "transfer", "orthogonal", "gram", "orthogonal_gram")
BUCKETS = ("clean", "edits", "regen06", "reprompt")


def bound(benign, missed):
    """Sharp, labeled-sample bound. This result is never passed to the verifier."""
    x = np.asarray(benign, dtype=float)
    y = np.asarray(missed, dtype=float)
    require(
        x.ndim == y.ndim == 2 and x.shape[1] == y.shape[1] and x.shape[1] > 0,
        "Mismatched distance features",
    )
    require(np.isfinite(x).all() and np.isfinite(y).all(), "Invalid distances")
    if not len(x) or not len(y):
        return None
    dominated = (x[None, :, :] >= y[:, None, :]).all(axis=2)
    loss = dominated.any(axis=0)
    return {
        "min_lost_if_all_rejected": int(loss.sum()),
        "per_miss_lower_bounds": dominated.sum(axis=1).tolist(),
        "separable_without_loss": int((~dominated.any(axis=1)).sum()),
        "above_all_benign": (y > x.max(axis=0)).sum(axis=0).tolist(),
    }


def rotate_ids(tokens, draws):
    unique, lookups = np.unique(tokens, return_inverse=True)
    samples = []
    for text in unique:
        seed = int.from_bytes(sha256(f"channel/{SEED}/{text}".encode()).digest()[:16], "big")
        x = np.random.default_rng(seed).standard_normal((draws, 4, 4))
        q, r = np.linalg.qr(x)
        samples.append(q * np.where(np.diagonal(r, axis1=-2, axis2=-1) < 0.0, -1.0, 1.0)[:, None, :])
    return np.array(samples).transpose(1, 0, 2, 3), lookups.reshape(-1)


def randomized(raw, labels, tokens, draws):
    rotations, lookups = rotate_ids(tokens, draws)
    time = np.random.default_rng(SEED).standard_normal((draws, 4, 4))
    for k in ("template_rotation", "dense_time"):
        flags = []
        for i in range(0, draws, 8):
            if k == "template_rotation":
                batch = raw.reshape(len(raw), 64, 4) @ rotations[i : i + 8, lookups]
            else:
                batch = np.einsum("dat,nbtj->dnbaj", time[i : i + 8], raw, optimize=True)
            _, limit, d = loo(batch.reshape(len(batch), len(raw), 4, -1), labels)
            flags.append(d > limit[:, None])
        yield k, np.concatenate(flags)


def fixed_measurements(rows, cal):
    """Return four-band distances and their key-held-out calibration limits."""
    keys = {block: i for i, (block, _) in enumerate(blocks("calibration"))}
    entries = []
    for r in [*cal, *rows]:
        obs = Observation.parse(r["observation"])
        if obs.status == "decoded" and pilot_failure(obs.reading) is None:
            entries.append((r, obs))
    labels = np.array([keys.get(r["block"], -1) for r, _ in entries])
    raw = np.array([o.path.transfer for _, o in entries]).reshape(-1, 4, 4, 16)
    residual = np.array([o.path.residual for _, o in entries]).reshape(-1, 4, 3, 16)
    features = (
        raw[:, :, -1:],
        raw,
        residual,
        raw @ raw.swapaxes(-2, -1),
        residual @ residual.swapaxes(-2, -1),
    )
    metrics = [loo(x.reshape(1, len(x), 4, -1), labels) for x in features]
    distances = np.column_stack([v[2][0] for v in metrics])
    limits = np.array([v[1][0] for v in metrics])
    return entries, labels, raw, distances, limits


def diagnostic(rows, cal, policy_map, draws=DRAWS):
    entries, labels, raw, distances, _ = fixed_measurements(rows, cal)
    tokens = [f"{r['block']}/{o.index}" for r, o in entries]
    groups = np.array(
        [
            [r["condition"] in BINS[k] and r["group"] != "calibration" for k in BUCKETS]
            for r, _ in entries
        ]
    )
    result = {}
    exposures = {}
    for name, policy in policy_map.items():
        passed = np.array([decide(o, policy).accepted for _, o in entries])
        before = np.array([decide(o, policy, use_path=False).accepted for _, o in entries])
        masks = groups & before[:, None]
        keep = passed & groups[:, :3].any(axis=1)
        at_risk = passed & groups[:, 3]
        exposures[name] = masks.astype(int)
        misses = [
            {"uid": r["uid"], "condition": r["condition"]}
            for j, (r, _) in enumerate(entries)
            if at_risk[j]
        ]
        result[name] = {
            "exposed": masks.sum(axis=0).tolist(),
            "random": {},
            "accepted_benign": int(keep.sum()),
            "accepted_reprompts": len(misses),
            "affected_sources": len({x["uid"] for x in misses}),
            "misses": misses,
            "monotone": bound(distances[keep], distances[at_risk]),
        }
    for key, flags in randomized(raw, labels, tokens, draws):
        for name, masks in exposures.items():
            result[name]["random"][key] = (flags.astype(int) @ masks).tolist()
    return result


def compute(panel, draws=DRAWS):
    cal, _ = calibration()
    if panel == "selection":
        policies = profiles(cal)
        records, _ = load_panel(SELECTION / "blocks")
    elif panel == "holdout":
        from .final import DEST, read_final
        from .holdout import code_pin, deployed

        name, p = deployed()
        arm = "instance" if p.instance_only else "main"
        policies = {name: p}
        records = {arm: read_final(DEST / "blocks", name, p, code_pin(p))[0]}
    else:
        raise ValueError("Unexpected evaluation panel")
    results = {}
    for arm, rows in records.items():
        matched = {k: v for k, v in policies.items() if k.startswith(arm + "_")}
        results.update(diagnostic(rows, cal[arm], matched, draws))
    return {"seed": SEED, "draws": draws, "statistics": STATS, "columns": BUCKETS, "profiles": results}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--panel", choices=("selection", "holdout"), required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    dest = args.out if args.out else HOME / "evidence" / args.panel
    publish({"diagnostics.json": packed(compute(args.panel))}, dest, args.check)


if __name__ == "__main__":
    main()
