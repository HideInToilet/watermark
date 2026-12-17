"""Blind multi-state sign recovery and out-of-fold inversion equalization."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pilotbind.carrier import latent_to_dct
from pilotbind.channel import BANDS, RADIUS, SIZE, Sketch
from pilotbind.trajectory import STEPS

# Adjacent channels of one frequency always belong to the same fold.
_FOLDS = np.random.default_rng(771162).permutation(4096) % 4
_SPATIAL = tuple(mask[:4096] for _, mask, _ in BANDS)


def states(trace):
    if set(trace) != set(STEPS) or any(
        np.shape(x) != (4, 64, 64) or not np.isfinite(x).all() for x in trace.values()
    ):
        raise ValueError("Expected five finite SD 2.1 states")
    return np.stack([latent_to_dct(trace[t]).reshape(4, -1) for t in STEPS])


def normalize_shells(x):
    a = x.copy()
    for mask in _SPATIAL:
        y = x[:, mask]
        a[:, mask] = y / np.maximum(np.sqrt(np.mean(y**2, axis=1, keepdims=True)), 1e-6)
    a[:, RADIUS[:4096] < 4] *= 0.25
    return a


def candidates(x):
    """The list has a fixed budget. Every candidate requires its own keyed integrity check."""
    yield "endpoint", x[-1]
    yield "early", x[1]
    yield "middle", normalize_shells(x[2])
    yield "start", normalize_shells(x[0])
    yield "combined", 0.5 * (normalize_shells(x[-1]) + normalize_shells(x[1]))


@dataclass(frozen=True)
class Frame:
    index: int
    signs: np.ndarray
    view: str


def recover(key, x):
    for view, z in candidates(x):
        decoded = key.decode_blind(z.ravel())
        if decoded["detected"]:
            return Frame(int(decoded["index_hat"]), decoded["sigma_hat"], view)
    return None


def equalize(x, reference, ridge=0.015):
    """Predict each held-out frequency from its own trace.

    Regress the *other* frequencies' decoded reference on their trajectories.
    Fit a 4 by 20 transfer matrix separately for each band and training fold.
    No target pixel, source descriptor or edit name is used. Scale is fixed
    within each band so that magnitude differences between channels remain
    identifiable. The reference is the unmodulated pilot times decoded signs.
    """
    if x.shape != (len(STEPS), 4, 4096) or np.shape(reference) != (SIZE,):
        raise ValueError("Expected DCT states and a full pilot")
    if not np.isfinite(x).all() or not np.isfinite(reference).all() or not 0 < ridge <= 1:
        raise ValueError("Invalid equalizer input")
    a = x.reshape(-1, 4096)
    b = reference.reshape(4, 4096)
    y = np.zeros_like(b, dtype=np.float64)
    for mask in _SPATIAL:
        for fold in range(4):
            train = mask & (_FOLDS != fold)
            test = mask & (_FOLDS == fold)
            u = a[:, train]
            scale = np.maximum(np.sqrt(np.mean(u**2, axis=1, keepdims=True)), 1e-6)
            u = u / scale
            gram = u @ u.T
            gram.flat[:: len(gram) + 1] += ridge * u.shape[1]
            weights = np.linalg.solve(gram, u @ b[:, train].T)
            y[:, test] = weights.T @ (a[:, test] / scale)
    return y.ravel()


def projected_scores(estimate, sketch: Sketch, signs, features):
    r = sketch.observe(estimate, signs, features)
    if not r.scores or r.information < 1e-4:
        return {}
    z = np.array([v.signed_z for v in r.bands.values()])
    signed = float(z @ np.sqrt([v.n / SIZE for v in r.bands.values()]))
    corr = float(estimate @ signs) / max(math.sqrt(SIZE) * np.linalg.norm(estimate), 1e-9)
    return {
        **r.scores,
        "precision": math.sqrt(r.information),
        "pilot": r.all_z,
        "shell": r.shell_z,
        "signed": signed,
        "corr": float(corr),
    }
