"""Tripwire-WM (DINOv2 + SemBind128, Table 7) on the paired SD 2.1 backend.

Reconstruction from Wang et al., arXiv:2611.25226, Algorithms 1–3 and
Appendices A, B, D. See tripwire.md for calibration and implementation details.
"""

from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass

import numpy as np
from scipy.special import erfinv

from . import tripwire_polar as polar
from .sembind_signs import derive, get_sign_layer

METHODS = ("tripwire_gspp", "tripwire_prc")
REFERENCE_LIMIT = 2.0
# Algorithm 3. Frozen disagreement counts from 500 auxiliary draft/release
# pairs. Thresholds are from a separate panel of 500 pairs, in natural logs.
# fmt: off
DISAGREEMENTS = (
    32, 33, 34, 43, 32, 24, 23, 40, 33, 26, 29, 33, 45, 31, 19, 41,
    34, 39, 31, 31, 29, 47, 32, 46, 46, 24, 33, 36, 36, 31, 40, 28,
    42, 29, 35, 41, 32, 31, 26, 34, 32, 29, 43, 39, 28, 37, 52, 38,
    30, 36, 36, 40, 31, 41, 33, 28, 33, 47, 26, 36, 40, 39, 22, 35,
    41, 47, 50, 32, 29, 37, 37, 36, 41, 24, 41, 36, 29, 40, 44, 30,
    41, 34, 40, 25, 35, 38, 34, 33, 33, 41, 37, 34, 44, 30, 28, 31,
    37, 46, 32, 25, 33, 35, 28, 30, 34, 34, 15, 28, 26, 33, 29, 39,
    28, 37, 37, 33, 34, 42, 38, 32, 30, 48, 25, 30, 40, 36, 34, 37,
)
# fmt: on
PROBS = np.clip((np.asarray(DISAGREEMENTS) + 0.5) / 501.0, 0.001, 0.499)
PROBS.flags.writeable = False
NATIVE = -62.436862871639164  # t = 99.5%
STRICT = -15.885868470073836  # t = 98%


def _layer(method):
    if method not in METHODS:
        raise ValueError("Unknown Tripwire-WM sign layer")
    return method.removeprefix("tripwire_")


def _index(index):
    if type(index) is not int or not 0 <= index < 2**32:
        raise ValueError("Expected an unsigned 32-bit generation index")
    return index


def _sign_rng(key, seed):
    stream = derive(key, b"sample/" + int(seed).to_bytes(8, "big"))
    return np.random.default_rng(int.from_bytes(stream, "big"))


@dataclass(frozen=True)
class Field:
    """Two half-normal magnitudes per coordinate and the one-time pad."""

    reference: np.ndarray
    reflected: np.ndarray
    pad: np.ndarray

    @classmethod
    def from_key(cls, key, index):
        if not isinstance(key, bytes) or len(key) != 32:
            raise ValueError("Expected a 32-byte evaluation key")
        secret = hmac.digest(key, b"frontier/tripwire/1/prng", "sha256")
        seed = hashlib.sha256(_index(index).to_bytes(4, "big") + secret).digest()
        stream = hashlib.shake_256(b"magnitude/" + seed).digest(8 * polar.SIZE)
        pad = hashlib.shake_256(b"pad/" + seed).digest(polar.SIZE // 8)
        # Midpoints on a 52-bit grid keep both quantiles strictly inside (0, 1).
        cells = np.frombuffer(stream, dtype=">u8") >> 12
        q = (cells.astype(np.float64) + 0.5) / 2**52
        return cls(
            math.sqrt(2) * erfinv(q),
            math.sqrt(2) * erfinv(1.0 - q),
            np.unpackbits(np.frombuffer(pad, np.uint8)),
        )

    def embed(self, commitment):
        choice = polar.encode(commitment) ^ self.pad
        return np.where(choice, self.reflected, self.reference)

    def read(self, signed):
        """Equations 4 and 8–10. Fit the scalar channel before decoding."""
        center = (self.reference + self.reflected) / 2
        gain = float(np.clip((signed @ center) / (center @ center), 0.3, 3.0))
        residual = signed - gain * center
        delta = gain * (self.reference - self.reflected) / 2
        variance = max(float(np.mean(residual**2 - delta**2)), 1e-4)
        # Difference of squared distances, including the sign of the pad.
        llr = (1.0 - 2.0 * self.pad) * 2.0 * delta * residual / variance
        x, y = signed - signed.mean(), center - center.mean()
        norm = float(np.linalg.norm(x) * np.linalg.norm(y))
        if not math.isfinite(norm) or norm == 0:
            raise ValueError("Undefined reference-field statistic")
        reference_z = math.sqrt(polar.SIZE) * float(x @ y) / norm
        return polar.decode(llr), {"gain": gain, "variance": variance, "reference_z": reference_z}


def semantic_score(mismatch):
    """Equation 3, with one bit per disagreement in the released masker order."""
    bits = np.asarray(mismatch)
    if bits.shape != (polar.HASH_BITS,) or not np.isin(bits, [0, 1]).all():
        raise ValueError("Expected 128 binary disagreements")
    return float(np.where(bits, np.log(2 * PROBS), np.log(2 * (1 - PROBS))).sum())


def classify(method, row, point=None):
    """Algorithm 2. The reference field is consulted only on a failed CRC."""
    _layer(method)
    limit = NATIVE if point is None else point["minimum_score"]
    if limit not in (NATIVE, STRICT):
        raise ValueError("Expected a frozen genuine-side threshold")
    if row["index_hat"] is None:
        return "N"
    _index(row["index_hat"])
    if row["mismatch"] is None:
        z = row["reference_z"]
        if not math.isfinite(z):
            raise ValueError("Non-finite reference-field statistic")
        return "F" if z < REFERENCE_LIMIT else "U"
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(row["mismatch"]), dtype=np.uint8))
    score = semantic_score(bits)
    if not math.isclose(score, row["score"], abs_tol=1e-10, rel_tol=0):
        raise ValueError("Semantic score disagrees with the mismatch record")
    return "W" if score >= limit else "F"


def calibrate(method, rows):
    """Keep the sign evidence gate fixed and apply the predeclared null cap."""
    _layer(method)
    if len(rows) != 1000:
        raise ValueError("Tripwire-WM calibration requires 1,000 null images")
    for limit in (NATIVE, STRICT):
        point = {"minimum_score": limit}
        if sum(classify(method, r, point) == "W" for r in rows) <= 5:
            return point
    raise ValueError("Neither frozen Tripwire-WM threshold meets the null cap")


def _masker(backend):
    from .sembind import Masker

    return Masker(backend)


class Adapter:
    """Blind issuer and verifier. Only the fixed masker and backend persist."""

    def __init__(self, method, backend):
        self.layer = _layer(method)
        self.backend = backend
        self.masker = _masker(backend)

    def _hashes(self, images):
        values = np.asarray(self.masker(images))
        if values.shape != (len(images), 1024) or not np.isin(values, [0, 1]).all():
            raise ValueError("Expected the released 1024-bit SemBind masker")
        return values[:, : polar.HASH_BITS].astype(np.uint8)

    def issue(self, prompts, key, seeds, indices):
        if not prompts or len(prompts) != len(seeds) or len(prompts) != len(indices):
            raise ValueError("Invalid Tripwire-WM issuance batch")
        if len(set(indices)) != len(indices):
            raise ValueError("Repeated index in issuance batch")
        layer = get_sign_layer(self.layer, key)
        fields = [Field.from_key(key, i) for i in indices]
        signs = [
            layer.encode_signs(i, _sign_rng(key, s))[0] for i, s in zip(indices, seeds, strict=True)
        ]
        draft = np.stack([b * f.reference for b, f in zip(signs, fields, strict=True)])
        hashes = self._hashes(self.backend.generate(prompts, draft.reshape(-1, 4, 64, 64)))
        final = np.stack([b * f.embed(h) for b, f, h in zip(signs, fields, hashes, strict=True)])
        return self.backend.generate(prompts, final.reshape(-1, 4, 64, 64))

    def score(self, images, traces, keys):
        if not images or len(images) != len(traces) or len(images) != len(keys):
            raise ValueError("Invalid Tripwire-WM verification batch")
        rows, decoded = [], []
        for trace, key in zip(traces, keys, strict=True):
            endpoint = np.asarray(trace[50], dtype=np.float64)
            if endpoint.shape != (4, 64, 64) or not np.isfinite(endpoint).all():
                raise ValueError("Invalid SD 2.1 inversion endpoint")
            z = endpoint.ravel()
            evidence = get_sign_layer(self.layer, key).decode_blind(z)
            index = evidence["index_hat"]
            row = {"index_hat": index}
            if self.layer == "gspp":
                row["gs_matches"] = evidence["gs_matches"]
            if evidence["detected"]:
                field = Field.from_key(key, index)
                h, channel = field.read(evidence["sigma_hat"] * z)
                row.update(channel, mismatch=None, score=None)
                if h is not None:
                    decoded.append((len(rows), h))
            rows.append(row)

        # Without a valid commitment no decision depends on the query hash.
        if decoded:
            hashes = self._hashes(images)
            for pos, commitment in decoded:
                diff = commitment ^ hashes[pos]
                rows[pos].update(mismatch=np.packbits(diff).tobytes().hex(), score=semantic_score(diff))
        return rows
