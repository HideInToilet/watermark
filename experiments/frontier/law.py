"""Latent Angular Watermarking, arXiv:2607.22386. Shared-key, seven-copy setting."""

from functools import lru_cache

import numpy as np

from .controls import unmarked
from .sembind_signs import derive

METHODS = ("law", "law_circular")
BITS, R = 512, 7
PAIRS = BITS * R


@lru_cache(maxsize=24)
def owner(key):
    rng = np.random.default_rng(int.from_bytes(derive(key, b"law/message"), "big"))
    return rng.integers(0, 2, BITS, dtype=np.uint8)


def split(z):
    if z.shape != (4, 64, 64) or not np.isfinite(z).all():
        raise ValueError("Expected a single diffusion latent")
    p = z.reshape(-1, 2)
    return p[:PAIRS], p[PAIRS : 2 * PAIRS]


def embed(key, z):
    out = np.array(z, dtype=np.float64, copy=True, order="C")
    x, r = split(out)
    angle = np.arctan2(r[:, 1], r[:, 0]) + np.pi * (0.5 - np.tile(owner(key), R))
    length = np.linalg.norm(x, axis=1)
    x[:, 0], x[:, 1] = length * np.cos(angle), length * np.sin(angle)
    return out


def read(key, z):
    x, r = split(np.asarray(z, dtype=np.float64))
    delta = np.arctan2(x[:, 1], x[:, 0]) - np.arctan2(r[:, 1], r[:, 0])
    reference = owner(key)

    def matches(bits):
        votes = bits.reshape(R, BITS).sum(axis=0) > R // 2
        return int((votes == reference).sum())

    return {
        "law": matches(delta <= 0),
        "law_circular": matches(np.angle(np.exp(1j * delta)) <= 0),
    }


def score(method, row):
    if method not in METHODS or type(row[method]) is not int or not 0 <= row[method] <= BITS:
        raise ValueError("Invalid LAW evidence")
    return row[method]


def classify(method, row, point=None):
    if point is None or point["method"] != method:
        raise ValueError("Expected an independent LAW cutoff")
    limit = point["minimum_matches"]
    if type(limit) is not int or not 1 <= limit <= BITS:
        raise ValueError("Invalid LAW count threshold")
    return "W" if score(method, row) >= limit else "N"


def calibrate(method, rows, *, native=False):
    if len(rows) != 1000:
        raise ValueError("LAW needs all negative calibration rows")
    counts = sorted((score(method, row) for row in rows), reverse=True)
    threshold = counts[10 if native else 5] + 1
    if threshold > BITS:
        raise ValueError("No feasible LAW count threshold")
    return {"method": method, "minimum_matches": threshold}


class Adapter:
    def __init__(self, method, backend):
        if method not in METHODS:
            raise ValueError("Unknown LAW configuration")
        self.backend = backend

    def issue(self, prompts, key, seeds, indices):
        if not prompts or len(prompts) != len(indices) or len(prompts) != len(seeds):
            raise ValueError("Unpaired LAW batch")
        return self.backend.generate(prompts, np.stack([embed(key, unmarked(s)) for s in seeds]))

    def score(self, images, traces, keys):
        if not images or not len(images) == len(traces) == len(keys):
            raise ValueError("Unpaired LAW query")
        return [read(k, p[50]) for p, k in zip(traces, keys, strict=True)]
