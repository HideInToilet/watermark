"""Paired inference on sources and issuer-key blocks. All tests are two-sided."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.stats import beta

from .suite import FAMILY, GS_FOCUS

BOOTSTRAPS = 50000
RNG_SEED = 20261217
ENDPOINTS = ("clean", "edits", "reprompt_sd21", "reprompt_sd15")
FOCUS = ("blur3", "median7")
CANDIDATE = "pilotbind"
COST_CONTROL = "pilotbind_2p"
GS_CANDIDATE = "pilotbind_gspp"
COMPARATORS = tuple(m for m in FAMILY if m not in {CANDIDATE, COST_CONTROL, GS_CANDIDATE})
GS_COMPARATORS = tuple(m for m in GS_FOCUS if m != GS_CANDIDATE)
FAMILIES = {CANDIDATE: COMPARATORS, GS_CANDIDATE: GS_COMPARATORS}
ALPHA = 0.05 / len(FAMILIES)


@lru_cache(maxsize=4096)
def clopper(successes, total):
    if not 0 <= successes <= total or total <= 0:
        raise ValueError("Invalid binomial data")
    a = 0.0 if successes == 0 else float(beta.ppf(0.025, successes, total - successes + 1))
    b = 1.0 if successes == total else float(beta.ppf(0.975, successes + 1, total - successes))
    return a, b


@lru_cache(maxsize=4096)
def _distribution(magnitudes):
    # The coefficient at j in product (1 + x**w) counts the subsets of
    # unsigned changes whose sum is j. Python integers retain exact multiplicity.
    counts = [1]
    for w in magnitudes:
        updated = counts + [0] * w
        for j, c in enumerate(counts):
            updated[j + w] += c
        counts = updated
    return counts


def exact(changes):
    """Two-sided sign randomization on integer changes; McNemar for binary pairs."""
    x = np.asarray(changes)
    if x.ndim != 1 or not len(x) or x.dtype.kind not in "iu":
        raise ValueError("Supply one integer difference per independent unit")
    target = abs(sum(map(int, x)))
    if target == 0:
        return 1.0
    magnitudes = tuple(sorted(abs(int(i)) for i in x if i))
    if magnitudes[-1] == 1:
        count = len(magnitudes)
        tail = sum(math.comb(count, k) for k in range((count - target) // 2 + 1))
        return (2 * tail) / (1 << count)
    counts = _distribution(magnitudes)
    half = (sum(magnitudes) - target) // 2
    return 2 * sum(counts[: half + 1]) / (1 << len(magnitudes))


def holm(pvalues):
    p = np.asarray(pvalues, float)
    if p.ndim != 1 or not len(p) or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Invalid family of p-values")
    order = np.argsort(p, kind="stable")
    corrected = np.empty_like(p)
    corrected[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return corrected


@lru_cache(maxsize=16)
def resamples(n):
    if not 2 <= n <= 50:
        raise ValueError("Expected independent key blocks")
    weights = (
        np.random.default_rng(RNG_SEED)
        .multinomial(n, np.repeat(1 / n, n), size=BOOTSTRAPS)
        .astype(np.float64)
    )
    weights.flags.writeable = False
    return weights


def block_sums(values, blocks):
    x = np.asarray(values)
    k = np.asarray(blocks)
    if x.ndim != 1 or x.shape != k.shape or not len(x) or not np.isfinite(x).all():
        raise ValueError("Unpaired key blocks")
    keys = np.unique(k)
    return np.array([np.sum(x[k == v]) for v in keys]), np.array([(k == v).sum() for v in keys])


@lru_cache(maxsize=8192)
def _limits(totals, sizes, scale):
    if len(totals) < 2:
        return None, None
    counts = resamples(len(totals))
    means = (counts @ totals) / (scale * (counts @ sizes))
    return tuple(map(float, np.quantile(means, [0.025, 0.975])))


def interval(values, blocks, scale=1):
    if not scale > 0:
        raise ValueError("Invalid scale")
    totals, sizes = block_sums(values, blocks)
    return _limits(tuple(map(float, totals)), tuple(map(int, sizes)), scale)


def paired(ours, theirs, blocks, scale, *, lower=False):
    """Orient differences so that a positive value always favors PilotBind."""
    a, b = np.asarray(ours), np.asarray(theirs)
    if (
        a.shape != b.shape
        or a.ndim != 1
        or not len(a)
        or any(x.dtype.kind not in "iu" or np.any(x < 0) or np.any(x > scale) for x in (a, b))
        or type(scale) is not int
        or scale < 1
    ):
        raise ValueError("Bad paired counts")
    diff = a.astype(np.int64) - b.astype(np.int64)
    if lower:
        diff = -diff
    n = len(a)
    bykey, _ = block_sums(diff, blocks)
    lo, hi = interval(diff, blocks, scale)
    return {
        "n_sources": n,
        "denominator": n * scale,
        "ours": int(a.sum()),
        "theirs": int(b.sum()),
        "lower_better": int(lower),
        "advantage": float(diff.mean() / scale),
        "lo": lo,
        "hi": hi,
        "sources_better": int((diff > 0).sum()),
        "sources_worse": int((diff < 0).sum()),
        "sources_equal": int((diff == 0).sum()),
        "source_p": exact(diff),
        "keys_better": int((bykey > 0).sum()),
        "keys_worse": int((bykey < 0).sum()),
        "keys_equal": int((bykey == 0).sum()),
        "key_p": exact(bykey),
    }


def apply_correction(pairs, reference=CANDIDATE):
    """Reserve half the family-wise error budget for each preregistered comparison."""
    expected = {(m, t) for m in FAMILIES[reference] for t in ENDPOINTS}
    names = [(r["method"], r["task"]) for r in pairs]
    if (
        set(names) != expected
        or len(names) != len(expected)
        or any(r.get("reference", reference) != reference for r in pairs)
    ):
        raise ValueError("The test family is incomplete")
    adjusted = holm([r["source_p"] for r in pairs])
    adjusted_key = holm([r["key_p"] for r in pairs])
    for row, p, q in zip(pairs, adjusted, adjusted_key, strict=True):
        row.update(
            holm_p=float(p),
            key_holm_p=float(q),
            supported=int(p <= ALPHA and row["lo"] is not None and row["lo"] > 0),
            key_supported=int(q <= ALPHA and row["lo"] is not None and row["lo"] > 0),
        )
    return pairs
