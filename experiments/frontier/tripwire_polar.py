"""Tripwire-WM, Appendix B. CRC24C-aided polar code on the SD 2.1 magnitude channel."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import roots_legendre

SIZE = 16_384
HASH_BITS = 128
CRC_BITS = 24
LIST_SIZE = 8


def crc24c(bits):
    """MSB-first augmented division with a 24-bit all-ones initial register."""
    residue = 0xFFFFFF
    for bit in [*bits, *([0] * CRC_BITS)]:
        residue = (residue << 1) | int(bit)
        if residue >> CRC_BITS:
            residue ^= 0x1B2B117
    return np.unpackbits(np.frombuffer(residue.to_bytes(3, "big"), dtype=np.uint8))


@lru_cache(maxsize=1)
def information_set():
    """Reliability ordering by Gaussian density evolution at mean LLR 0.5.

    For X ~ N(m, 2m), phi(m) = 1 - E[tanh(X/2)]. The Fourier transform of
    sech gives phi(m) = exp(-m/4) * integral exp(-m t²) / cosh(pi t) dt
    over the real line. Rescale t to resolve the peak even for very large m.
    The log form avoids loss of the most reliable channels to underflow.
    """
    nodes, weights = roots_legendre(80)
    grid = 8.0 * (nodes + 1.0)
    weights = 16.0 * weights

    def log_phi(m):
        t = grid / np.sqrt(1.0 + m[:, None])
        integral = (np.exp(-m[:, None] * t**2) / np.cosh(np.pi * t)) @ weights
        return -0.25 * m + np.log(integral) - 0.5 * np.log1p(m)

    means = np.array([0.5])
    while len(means) < SIZE:
        # A minus child satisfies phi(m-) = phi(m) * (2 - phi(m)).
        # Channels below 1e-12 cannot reach the information set in 14 levels.
        live = means > 1e-12
        hi = means[live]
        lo = np.zeros_like(hi)
        p = log_phi(hi)
        goal = p + np.log(2.0 - np.exp(p))
        for _ in range(42):
            mid = (hi + lo) / 2
            small = log_phi(mid) > goal
            lo, hi = np.where(small, mid, lo), np.where(small, hi, mid)
        nxt = np.zeros(2 * len(means))
        nxt[::2][live] = (hi + lo) / 2
        nxt[1::2] = 2.0 * means
        means = nxt
    info = np.sort(np.argsort(means, kind="stable")[-(HASH_BITS + CRC_BITS) :])
    info.flags.writeable = False
    return info


def encode(commitment):
    h = np.asarray(commitment)
    if h.shape != (HASH_BITS,) or not np.isin(h, (0, 1)).all():
        raise ValueError("Expected 128 binary hash bits")
    code = np.zeros(SIZE, dtype=np.uint8)
    code[information_set()] = np.concatenate((h, crc24c(h)))
    width = 1
    while width < SIZE:
        pairs = code.reshape(-1, 2, width)
        pairs[:, 0] ^= pairs[:, 1]
        width *= 2
    return code


def _list_decode(llr, info, limit):
    """Exact SCL path metrics. A subtree returns the surviving path ancestry.

    Only frozen and repetition subtrees are collapsed. Neither contains any
    branching before its last bit, so this leaves list pruning unchanged.
    """

    def visit(y, cost, history, offset, begin, end):
        paths, width = y.shape
        if begin == end:
            penalty = np.logaddexp(0.0, -y).sum(axis=1)
            return np.zeros_like(y, dtype=np.uint8), cost + penalty, history, np.arange(paths)
        if end == begin + 1 and info[begin] == offset + width - 1:
            zero = cost + np.logaddexp(0.0, -y).sum(axis=1)
            one = cost + np.logaddexp(0.0, y).sum(axis=1)
            costs = np.concatenate([zero, one])
            keep = np.argsort(costs, kind="stable")[:limit]
            parents = keep % paths
            bit = (keep >= paths).astype(np.uint8)
            updated = history[parents]
            updated[:, begin] = bit
            return np.broadcast_to(bit[:, None], (len(keep), width)), costs[keep], updated, parents

        half = width // 2
        middle = np.searchsorted(info, offset + half)
        a, b = y[:, :half], y[:, half:]
        # log((1 + exp(a+b)) / (exp(a)+exp(b)))
        left_llr = np.logaddexp(0.0, a + b) - np.logaddexp(a, b)
        left, cost, history, lp = visit(left_llr, cost, history, offset, begin, middle)
        right_llr = b[lp] + np.where(left, -a[lp], a[lp])
        right, cost, history, rp = visit(right_llr, cost, history, offset + half, middle, end)
        return np.concatenate((left[rp] ^ right, right), axis=1), cost, history, lp[rp]

    history = np.zeros((1, len(info)), dtype=np.uint8)
    _, costs, candidates, _ = visit(llr[None, :], np.zeros(1), history, 0, 0, len(info))
    return candidates[np.argsort(costs, kind="stable")]


def decode(llr):
    """Return the best CRC-valid hash, or None on an unreadable commitment."""
    values = np.asarray(llr, dtype=np.float64)
    if values.shape != (SIZE,) or not np.isfinite(values).all():
        raise ValueError("Expected one finite log-likelihood ratio per coordinate")
    for path in _list_decode(values, information_set(), LIST_SIZE):
        h = path[:HASH_BITS]
        if np.array_equal(path[HASH_BITS:], crc24c(h)):
            return h.copy()
    return None
