"""Directional measurements on the same inversion used to recover the sign carrier."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .carrier import latent_to_dct
from .channel import RADIUS, SIZE

STEPS = (0, 15, 37, 45, 50)
WINDOWS = ((16, 24), (24, 40), (40, 56), (56, 72))
SHELLS = tuple((RADIUS[:4096] >= lo) & (RADIUS[:4096] < hi) for lo, hi in WINDOWS)


def normalize(x: np.ndarray) -> np.ndarray:
    """Normalize separately in each frequency band, preserving channel directions."""
    shape = x.shape
    a = x.reshape(len(WINDOWS), -1)
    denom = np.linalg.norm(a, axis=1)
    if not np.isfinite(denom).all() or np.min(denom) < 1e-10:
        raise ValueError("Empty trajectory")
    return (a / denom[:, None]).reshape(shape)


def _remove_endpoint(x: np.ndarray, last: np.ndarray) -> np.ndarray:
    gram = last @ last.T
    if np.linalg.cond(gram) > 1e8:
        raise ValueError("Singular endpoint")
    return x - np.linalg.solve(gram, last @ x.T).T @ last


@dataclass(frozen=True)
class PathStats:
    # Per-band transfer matrices, flattened in band, step, output, input order.
    transfer: tuple[float, ...]
    residual: tuple[float, ...]
    late: float

    def direction(self) -> np.ndarray:
        return normalize(np.asarray(self.transfer).reshape(4, 4, 4, 4))


def measure(trace: dict[int, np.ndarray], reference: np.ndarray) -> PathStats:
    """Reference = pilot amplitude times recovered signs, using no issued image."""
    if set(trace) != set(STEPS) or np.shape(reference) != (SIZE,):
        raise ValueError("Expected five scheduler states and a full pilot template")
    path = np.stack([latent_to_dct(trace[t]).reshape(4, -1) for t in STEPS])
    key = np.asarray(reference, dtype=np.float64).reshape(4, -1)
    if not np.isfinite(path).all() or not np.isfinite(key).all():
        raise ValueError("Non-finite trajectory")
    transfer, residual, late = [], [], []
    for j, mask in enumerate(SHELLS):
        xs = path[:, :, mask]
        k = key[:, mask]
        gram = k @ k.T
        if np.linalg.cond(gram) > 1e8:
            raise ValueError("Singular pilot template")
        project = np.linalg.solve(gram, k).T
        transfer.append(xs[[0, 1, 2, 4]] @ project)
        # Project both the queried states and template off the four endpoint channels.
        x_perp = _remove_endpoint(xs[:3].reshape(12, -1), xs[-1])
        k_perp = _remove_endpoint(k, xs[-1])
        gram_perp = k_perp @ k_perp.T
        if np.linalg.cond(gram_perp) > 1e8:
            raise ValueError("Singular residual")
        residual.append((x_perp @ np.linalg.solve(gram_perp, k_perp).T).reshape(3, 4, 4))
        if j >= 2:
            end = xs[-1].reshape(-1)
            end = end / np.linalg.norm(end)
            u, v = xs[3].reshape(-1), k.reshape(-1)
            u, v = u - (u @ end) * end, v - (v @ end) * end
            den = np.linalg.norm(u) * np.linalg.norm(v)
            if not np.isfinite(den) or den <= 1e-10:
                raise ValueError("Degenerate late alignment")
            late.append(float(np.clip((u @ v) / den, -1.0, 1.0)))
    transfer, residual = np.array(transfer), np.array(residual)
    if not np.isfinite(transfer).all() or not np.isfinite(residual).all():
        raise ValueError("Non-finite path statistics")
    return PathStats(
        tuple(transfer.ravel().tolist()), tuple(residual.ravel().tolist()), float(np.mean(late))
    )
