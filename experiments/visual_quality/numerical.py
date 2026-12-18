"""Distributional image quality and paired text-alignment statistics, in float64."""

from __future__ import annotations

import numpy as np


def matrix(x):
    z = np.asarray(x, dtype=np.float64)
    if z.ndim != 2 or min(z.shape) < 2 or not np.isfinite(z).all():
        raise ValueError("Expected multiple finite feature rows")
    return z


def two(x, y):
    x, y = matrix(x), matrix(y)
    if x.shape != y.shape:
        raise ValueError("Each comparison requires the same number of paired prompts")
    return x, y


def statistics(x):
    x = matrix(x)
    return {"mu": x.mean(axis=0), "sigma": np.cov(x, rowvar=False, ddof=1)}


def fid(x, y, *, compact=None):
    """Squared 2-Wasserstein distance of Gaussian fits, using sample covariance.

    The nonzero singular values of normalized Xc @ Yc.T sum to the Bures
    covariance affinity. For n below d this avoids a singular matrix square root.
    For larger panels use the equivalent symmetric PSD eigendecomposition.
    """
    x, y = two(x, y)
    n, d = x.shape
    mx, my = x.mean(0), y.mean(0)
    a, b = [(z - u) / np.sqrt(n - 1) for z, u in ((x, mx), (y, my))]
    if compact is None:
        compact = n <= d
    if compact:
        affinity = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    else:
        cx, cy = a.T @ a, b.T @ b
        w, v = np.linalg.eigh(cx)
        h = v * np.sqrt(np.maximum(w, 0))
        u = h.T @ cy @ h
        roots = np.linalg.eigvalsh(0.5 * (u + u.T))
        if roots[0] < -1e-8 * max(roots[-1], 1):
            raise ArithmeticError("Covariance product is not positive semidefinite")
        affinity = np.sqrt(np.maximum(roots, 0)).sum()
    scale = float(np.sum((mx - my) ** 2) + np.sum(a * a) + np.sum(b * b))
    value = scale - 2 * affinity
    if not np.isfinite(value) or value < -1e-6 * max(1.0, scale):
        raise ArithmeticError("Invalid FID calculation")
    return max(0.0, float(value))


def kid(x, y, block=256):
    """Unscaled polynomial KID over the full sets, excluding within-set diagonals."""
    x, y = two(x, y)
    n, d = x.shape
    if not isinstance(block, int) or block < 1:
        raise ValueError("Invalid block width")

    def total(a, b, within):
        s = 0.0
        for i in range(0, n, block):
            h = (a[i : i + block] @ b.T / d + 1) ** 3
            if within:
                idx = np.arange(len(h))
                h[idx, i + idx] = 0
            s += h.sum()
        return s / (n * (n - int(within)))

    value = total(x, x, True) + total(y, y, True) - 2 * total(x, y, False)
    if not np.isfinite(value):
        raise ArithmeticError("Non-finite KID")
    return float(value)


def clip_delta(values, baseline, blocks):
    """Compare paired unscaled cosine means using common 20-prompt key blocks."""
    data, ref = np.asarray(values, float), np.asarray(baseline, float)
    if data.ndim != 1 or data.shape != ref.shape or len(data) != len(blocks):
        raise ValueError("Unpaired image-text scores")
    if not all(np.isfinite(v).all() and np.max(np.abs(v)) <= 1.00001 for v in (data, ref)):
        raise ValueError("Invalid cosine similarities")
    labels = np.asarray(blocks)
    d = data - ref
    group = np.unique(labels)
    if len(group) < 2:
        raise ValueError("At least two blocks are required")
    sums = np.array([d[labels == k].sum() for k in group])
    counts = np.array([(labels == k).sum() for k in group])
    rng = np.random.default_rng(20261218)
    n = len(group)
    # Bounded allocations even with hundreds of key blocks.
    sampled = []
    for _ in range(50):
        ids = rng.integers(0, n, (1000, n))
        sampled.append(sums[ids].sum(1) / counts[ids].sum(1))
    lo, hi = np.quantile(np.concatenate(sampled), [0.025, 0.975])
    return {
        "n": len(data),
        "mean": float(data.mean()),
        "reference": float(ref.mean()),
        "delta": float(d.mean()),
        "lo": float(lo),
        "hi": float(hi),
    }
