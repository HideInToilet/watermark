"""The seed-recovery detector of arXiv:2612.01318, Algorithms 1–4*.

Only the binary decision is public. Intermediate cosines belong to the offline
experiment and provide no additional acceptance path.
"""

from __future__ import annotations

import hashlib
import hmac
import math
from functools import lru_cache

import numpy as np
from scipy.special import erf, ndtri

from .orthogonal import matrix
from .sembind_signs import SIGN_DENOM, N, derive, get_sign_layer

METHODS = ("suppression", "suppression_sign")
SEED = 100
WIDTH = 512
LIMIT = 1.0 / math.hypot(1.0, 1.3)
RULE = {"minimum_cosine": LIMIT}


def classify(method, row, point=None):
    if method not in METHODS or (point is not None and point != RULE):
        raise ValueError("Expected the fixed angular test")
    a, b = row["first"], row["second"]
    if any(v is not None and not -1 <= v <= 1 for v in (a, b)):
        raise ValueError("Invalid alignment")
    if b is not None and (a is None or a >= LIMIT):
        raise ValueError("Ineligible second reading")
    return "W" if any(v is not None and v >= LIMIT for v in (a, b)) else "N"


def calibrate(method, rows):
    if method not in METHODS or len(rows) != 1000:
        raise ValueError("Expected the unmarked calibration panel")
    return dict(RULE)


def uniforms(seed, n):
    # Midpoints at 52-bit precision, avoiding either endpoint of the normal CDF.
    values = hashlib.shake_256(seed).digest(8 * n)
    return ((np.frombuffer(values, dtype=">u8") >> 12).astype(float) + 0.5) * 2.0**-52


def vector(x):
    flat = np.asarray(x, dtype=np.float64).ravel()
    if flat.size != N or not np.isfinite(flat).all():
        raise ValueError("Expected a finite latent")
    return flat


def cosine(a, b):
    value = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.clip(value, -1.0, 1.0))


def detect(x, recover):
    """Test both reconstructions against the original latent, never the residual."""
    raw = {"first": None, "second": None}
    if not np.linalg.norm(x):
        return raw
    trial = recover(x)
    if trial is None:
        return raw
    raw["first"] = cosine(x, trial)
    if raw["first"] < LIMIT:
        residual = x - ((x @ trial) / (trial @ trial)) * trial
        if np.linalg.norm(residual):
            second = recover(residual)
            if second is not None:
                raw["second"] = cosine(x, second)
    return raw


class RotationCode:
    def __init__(self, key, *, hard):
        self.code = get_sign_layer("prc512", key).code
        self.prf = derive(key, b"encoder")
        self.hard = hard

    def lat(self, message):
        if message.shape != (WIDTH,) or not ((message == 0) | (message == 1)).all():
            raise ValueError("Expected 100 seed bits and 412 message bits")
        sigma = np.packbits(message[:SEED]).tobytes()
        code = self.code
        coins = uniforms(hmac.digest(self.prf, sigma, "sha256"), code.random + N)
        payload = np.concatenate((code.test, (coins[: code.random] < 0.5).astype(np.uint8), message))
        signs = -code.encode(payload)
        signs[coins[code.random :] < code.noise] *= -1
        half = np.abs(ndtri(uniforms(b"magnitudes/" + sigma, N)))
        return signs * half

    def encode(self, key, seed):
        sigma = derive(key, b"sigma/" + seed.to_bytes(8, "big"))
        m = np.zeros(WIDTH, dtype=np.uint8)
        m[:SEED] = np.unpackbits(np.frombuffer(sigma, dtype=np.uint8))[:SEED]
        return self.lat(m)

    def recover(self, x):
        # The PRC implementation uses +1 for bit zero, opposite to the paper.
        posterior = np.where(x >= 0, -1.0, 1.0) if self.hard else erf(-x / SIGN_DENOM)
        payload = self.code.decode(posterior)[0]
        if payload is None or not np.array_equal(payload[: len(self.code.test)], self.code.test):
            return None
        return self.lat(payload[-WIDTH:])


class Adapter:
    def __init__(self, method, backend):
        if method not in METHODS:
            raise ValueError("Unknown suppression scheme")
        self.backend = backend
        self.code = lru_cache(maxsize=12)(
            lambda k: RotationCode(k, hard=(method == "suppression_sign"))
        )

    def issue(self, prompts, key, seeds, indices):
        if not prompts or len(prompts) != len(seeds) or len(seeds) != len(indices):
            raise ValueError("Invalid message batch")
        x = np.stack([self.code(key).encode(key, s) for s in seeds]).astype(np.float32)
        z = x @ matrix(key)
        return self.backend.generate(prompts, z.reshape(-1, 4, 64, 64))

    def score(self, images, traces, keys):
        if not images or not len(images) == len(traces) == len(keys):
            raise ValueError("Unpaired detection batch")
        result = []
        for trace, key in zip(traces, keys, strict=True):
            x = vector(trace[50]).astype(np.float32) @ matrix(key).T
            result.append(detect(vector(x), self.code(key).recover))
        return result
