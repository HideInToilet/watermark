"""Zero-bit GZS-PRC and two matched-receiver versions of EigenMark."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from experiments.sd21.assets import file_hash

from .controls import unmarked
from .eigen_codec import SIZE, carrier, fourier, full_latent, spatial
from .eigen_fit import FITTED
from .eigen_prepare import signature
from .suite import EDITS, load

METHODS = ("eigen_full", "eigen_fourier", "eigen_learned")


class Coordinates:
    def __init__(self, method, variance, matrix=None):
        self.method = method
        self.variance = np.asarray(variance, np.float64)
        self.n = len(self.variance)
        self.matrix = matrix
        if (
            method not in METHODS
            or self.variance.ndim != 1
            or not 44 <= self.n <= SIZE
            or not np.isfinite(self.variance).all()
            or (self.variance <= 0).any()
            or (method == "eigen_full" and self.n != SIZE)
            or (matrix is not None) != (method == "eigen_learned")
            or (matrix is not None and matrix.shape != (SIZE, self.n))
        ):
            raise ValueError("Unrecognized receiver parameters")

    def project(self, z):
        if self.method == "eigen_full":
            return np.asarray(z, dtype=np.float64).reshape(-1, SIZE)
        x = fourier(z)
        return x[:, : self.n] if self.matrix is None else x @ self.matrix

    def encode(self, master, seeds):
        if self.method == "eigen_full":
            return np.stack([full_latent(master, s) for s in seeds])
        code = carrier(master, self.n)
        q = fourier(np.stack([unmarked(s) for s in seeds]))
        x = q[:, : self.n] if self.matrix is None else q @ self.matrix
        new = np.abs(x) * np.stack([code.encode(s) for s in seeds])
        if self.matrix is None:
            q[:, : self.n] = new
        else:
            q += (new - x) @ self.matrix.T
        return spatial(q).astype(np.float32)

    def score(self, z, keys):
        y = self.project(z)
        return [
            {"score": carrier(k, self.n).measure(v, self.variance)}
            for k, v in zip(keys, y, strict=True)
        ]


def receiver(method):
    if method == "eigen_full":
        return Coordinates(method, np.full(SIZE, 1.5))
    cfg = load(FITTED)
    if cfg["preparation"] != signature() or cfg["edits"] != list(EDITS) or cfg["neighbors"] != 8:
        raise ValueError("Incompatible fitted receiver")
    matrix = None
    if method == "eigen_learned":
        path = Path(os.environ["PILOTBIND_EIGEN"]) / "matrix.npy"
        if file_hash(path) != cfg["matrix"]:
            raise ValueError("The learned subspace differs from the registered matrix")
        matrix = np.load(path, allow_pickle=False, mmap_mode="r")
    return Coordinates(method, cfg[method]["variance"], matrix)


class Adapter:
    def __init__(self, method, backend):
        self.backend = backend
        self.reader = receiver(method)

    def issue(self, prompts, key, seeds, indices):
        if not prompts or not len(prompts) == len(seeds) == len(indices):
            raise ValueError("Invalid issuance batch")
        return self.backend.generate(prompts, self.reader.encode(key, seeds))

    def score(self, images, traces, keys):
        if not images or not len(images) == len(traces) == len(keys):
            raise ValueError("Unpaired query")
        return self.reader.score(np.stack([p[50] for p in traces]), keys)


def classify(method, row, point=None):
    if method not in METHODS or point is None or point["method"] != method:
        raise ValueError("Supply a frozen PRC threshold")
    if not math.isfinite(row["score"]) or not math.isfinite(point["strict_above"]):
        raise ValueError("Nonfinite PRC measurement")
    return "W" if row["score"] > point["strict_above"] else "N"


def calibrate(method, rows, *, native=False):
    if method not in METHODS or len(rows) != 1000 or not all(math.isfinite(r["score"]) for r in rows):
        raise ValueError("Expected the complete independent null calibration set")
    # Paper Alg. 1 uses strict exceedance of the ceil((1-alpha)*(n+1))-th
    # ascending observation at alpha=0.01. The common cap admits at most five.
    ordered = sorted(r["score"] for r in rows)
    index = math.ceil(0.99 * (len(rows) + 1)) - 1 if native else len(rows) - 6
    return {"method": method, "strict_above": ordered[index]}
