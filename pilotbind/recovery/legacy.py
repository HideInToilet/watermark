"""Read previously issued sign carriers, keeping a single independent owner comparison."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erf

from pilotbind.carrier import gf2_row_reduce_and_solve_packed
from pilotbind.channel import RADIUS


@dataclass(frozen=True)
class Estimate:
    score: float
    payload: np.ndarray
    signs: np.ndarray


def candidate(key, x, variance, iterations, *, damp=False):
    """Compute a candidate and its alignment using only the first half of the carrier."""
    from ldpc import bp_decoder

    if x.shape != (key.HALF,):
        raise ValueError("Candidate search must not see the owner coordinates")
    a = x.copy()
    if damp:
        a[:4096] *= 0.85
        a[RADIUS[: key.HALF] < 8] *= 0.25
        a = np.clip(a, -2.3, 2.3)
    post = erf(a / np.sqrt(2 * variance * (1 + variance)))
    post *= key._otp_sign * (1 - 2 * key.noise_rate)
    probs = np.clip((1 - np.abs(post)) / 2, 1e-6, 1 - 1e-6)
    decoder = bp_decoder(key.H, channel_probs=probs, max_iter=iterations, bp_method="product_sum")
    recovered = decoder.decode((post < 0).astype(np.uint8)).astype(np.uint8)
    odds = np.clip(decoder.log_prob_ratios, -40, 40)
    conf = 2 * np.abs(0.5 - 1 / (1 + np.exp(odds)))
    order = np.argsort(-conf, kind="mergesort")
    payload = gf2_row_reduce_and_solve_packed(key.G_lo[order], key.G_hi[order], recovered[order], key.k)
    if payload is None:
        return None
    signs = 1.0 - 2.0 * (((key.G_u8 @ payload) & 1) ^ key.otp_u8)
    score = float(signs @ x) / max(float(np.linalg.norm(x)) * np.sqrt(len(x)), 1e-12)
    return Estimate(score, payload, signs)


def best_index(key, raw, restored=None):
    """Adapt reliability to the observed signal. Never consult the owner during this search."""
    a = raw[: key.HALF]
    best = None
    for view in (a, None):
        if view is None:
            if restored is None:
                break
            view = np.asarray(restored(), np.float64).reshape(-1)[: key.HALF]
            if not np.isfinite(view).all() or view.size != key.HALF:
                break
        for var, rounds, damp in (
            (1.5, key.max_bp_iter, False),
            (2.3, 40, False),
            (1.9, 40, False),
            (2.3, 40, True),
            (2.7, 40, False),
        ):
            option = candidate(key, view, var, rounds, damp=damp)
            if option is None:
                continue
            # Keep scores comparable across views. Select against the unmodified query.
            score = float(option.signs @ a) / max(float(np.linalg.norm(a)) * np.sqrt(len(a)), 1e-12)
            if best is None or score > best.score:
                best = Estimate(score, option.payload, option.signs)
            if best.score >= 0.18:
                return best
    return best


class AdaptiveReaderKey:
    """One owner gate, the original raw-match boundary and original content template."""

    def __init__(self, key, restored=None):
        self.key = key
        self.k_prng = key.k_prng
        self.restored = restored

    def estimate(self, z):
        return best_index(self.key, z, self.restored)

    def decode_blind(self, endpoint):
        key = self.key
        z = np.asarray(endpoint, np.float64).reshape(-1)
        failed = {"detected": False, "index_hat": None, "sigma_hat": None}
        if z.size != 2 * key.HALF or not np.isfinite(z).all():
            return failed
        best = self.estimate(z)
        if best is None:
            return failed
        index = key._bits_to_index(best.payload[key.g : key.g + key.INDEX_BITS])
        owner = key.owner_rep ^ key._gs_stream_bits(index)
        matches = int(np.sum((z[key.HALF :] < 0) == owner))
        if matches < key.GS_RAW_THRESH:
            return failed
        return {
            "detected": True,
            "index_hat": index,
            "gs_raw_match": matches,
            "sigma_hat": np.concatenate([best.signs, 1.0 - 2.0 * owner]),
        }


class TemporalReaderKey(AdaptiveReaderKey):
    """Alternate reliability estimates from the two header channels only."""

    def __init__(self, key, trace, restored=None):
        super().__init__(key, restored)
        self.trace = trace

    def alternatives(self):
        from scipy.fft import dctn
        from scipy.ndimage import gaussian_filter

        first = np.asarray(self.trace[15][:2], np.float32)
        end = np.asarray(self.trace[50][:2], np.float32)
        local = np.sqrt(0.01 + gaussian_filter(end**2, (0, 2, 2)))
        for v in (
            first - gaussian_filter(first, (0, 1.5, 1.5)),
            end / local,
            first - 0.65 * gaussian_filter(first, (0, 2, 2)),
        ):
            y = dctn(v.astype(np.float64), axes=(1, 2), norm="ortho").ravel()
            yield y / max(float(np.std(y)), 1e-9)
        if self.restored is not None:
            yield np.asarray(self.restored(), np.float64).ravel()[: self.key.HALF]

    def estimate(self, z):
        a = z[: self.key.HALF]
        result = best_index(self.key, a)
        if result is not None and result.score >= 0.18:
            return result
        denom = max(np.linalg.norm(a) * np.sqrt(len(a)), 1e-12)
        for y in self.alternatives():
            if not np.isfinite(y).all() or y.size != len(a):
                continue
            for v in (2.4, 1.9, 3.3, 2.3):
                est = candidate(self.key, y, v, 40)
                if est is None:
                    continue
                score = float(a @ est.signs / denom)
                if result is None or score > result.score:
                    result = Estimate(score, est.payload, est.signs)
                if result.score >= 0.18:
                    return result
        return result
