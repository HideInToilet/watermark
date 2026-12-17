"""Fit EigenMark on independent data, with one receiver for the mixed prompt stratum."""

from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.sparse import csr_matrix

from experiments.sd21.assets import file_hash
from experiments.sd21.protocol import digest, hash_bytes

from .controls import BATCH
from .eigen_codec import SIZE, fourier, parameters
from .eigen_inputs import PUBLIC, verify
from .eigen_prepare import location, signature, verify_shard
from .panels import ROOT
from .suite import EDITS, load, save_once

NEIGHBORS = 8
FITTED = ROOT / "receiver.json"


def source(work, stage, first, records, stamp):
    rows = records[stage][first : first + BATCH]
    path = location(work, stage, first)
    z, y = verify_shard(path, rows, stamp)
    return fourier(z), fourier(y)


def whole(work, stage, records, stamp):
    blocks = [source(work, stage, j, records, stamp) for j in range(0, len(records[stage]), BATCH)]
    x, y = zip(*blocks, strict=True)
    return np.concatenate(x), np.concatenate(y)


def regularize(errors, k=NEIGHBORS):
    """Retain the diagonal, mutual top-k absolute correlations and the full mean term."""
    n, d = errors.shape
    if n < 2 or not 0 <= k < d or not np.isfinite(errors).all():
        raise ValueError("Invalid subspace training input")
    mean = errors.mean(axis=0)
    centered = errors - mean
    cov = (centered.T @ centered) / n
    del centered
    std = np.sqrt(cov.diagonal())
    if np.any(std <= 0):
        raise ValueError("Zero-variance training coordinate")
    rows = np.repeat(np.arange(d, dtype=np.int32), k)
    cols = np.empty((d, k), np.int32)
    for i in range(d):
        vals = np.abs(cov[i]) / std
        vals[i] = -np.inf
        if k:
            # The ordering is decreasing, with ascending index at the boundary.
            level = np.partition(vals, d - k)[d - k]
            above = np.flatnonzero(vals > level)
            equal = np.flatnonzero(vals == level)
            cols[i] = np.r_[above, equal[: k - len(above)]]
    mask = csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols.ravel())), shape=(d, d))
    mutual = mask.multiply(mask.T).tocoo()
    diag = cov.diagonal().copy()
    selected = cov[mutual.row, mutual.col]
    # Reuse the dense array for the regularized matrix. Adding a diagonal
    # shift does not change the eigenbasis, even for a negative eigenvalue.
    np.multiply(mean[:, None], mean[None, :], out=cov)
    cov[mutual.row, mutual.col] += selected
    cov[np.diag_indices(d)] += diag
    return cov, int(mutual.nnz // 2)


def diagonalize(cov):
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or not np.isfinite(cov).all():
        raise ValueError("Expected a finite square covariance")
    vals, vectors = linalg.eigh(cov.T, driver="evd", overwrite_a=True, check_finite=False)
    if not np.isfinite(vals).all() or np.any(np.diff(vals) < 0):
        raise ValueError("Invalid eigenvalue ordering")
    pivot = np.argmax(np.abs(vectors), axis=0)
    vectors *= np.sign(vectors[pivot, np.arange(len(vals))])
    return vals, vectors


def criterion(original, estimated):
    """Equations 13 and 25, with the worst edit retained for each candidate dimension."""
    if original.ndim != 2 or estimated.ndim != 3 or estimated.shape[::2] != original.shape:
        raise ValueError("Unpaired projected coordinates")
    n, d = original.shape
    if (
        not n
        or d < 44
        or not estimated.shape[1]
        or not np.isfinite(estimated).all()
        or not np.isfinite(original).all()
    ):
        raise ValueError("Invalid validation data")
    s = np.arange(44, d + 1)
    checks, rate = np.array([parameters(int(j))[1:] for j in s]).T
    edits = []
    for t in range(estimated.shape[1]):
        chi = np.where((original >= 0) == (estimated[:, t] >= 0), 1.0, -1.0)
        sums = np.cumsum(chi, axis=1)[:, 43:]
        cubic = (sums**3 - (3 * s - 2) * sums).mean(axis=0)
        edits.append(cubic / (s * (s - 1) * (s - 2)))
    values = np.sqrt(checks) * (1 - 2 * rate) ** 3 * np.min(edits, axis=0)
    best = int(np.argmax(values))
    return int(s[best]), values


def summarize_dimension(x, y):
    length, values = criterion(x, y)
    return {
        "dimension": length,
        "objective": float(values[length - 44]),
        "profile_sha256": hash_bytes(values.tobytes()),
    }


def variance(plain, recovered):
    result = ((recovered - plain[:, None, :]) ** 2).mean(axis=(0, 1))
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("Invalid error moments")
    return result.tolist()


def digest_inputs(work, records):
    items = []
    for stage, rows in records.items():
        for j in range(0, len(rows), BATCH):
            with np.load(location(work, stage, j), allow_pickle=False) as f:
                items.append([stage, j, str(f["checksum"])])
    return digest(items)


def fit(work):
    start = time.monotonic()
    stamp = signature()
    records = verify(load(PUBLIC))
    root = work / "eigen"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "receiver.json").exists():
        info = load(root / "receiver.json")
        if (
            info["preparation"] != stamp
            or info["observations"] != digest_inputs(work, records)
            or info["matrix"] != file_hash(root / "matrix.npy")
        ):
            raise ValueError("Changed receiver state")
        return info
    print("reading", stamp)
    x, y = whole(work, "basis", records, stamp)
    print("fit", len(x), len(EDITS), round(time.monotonic() - start))
    y -= x[:, None, :]
    cov, pairs = regularize(y.reshape(-1, SIZE))
    del x, y
    gc.collect()
    print("diagonalize", pairs, round(time.monotonic() - start))
    vals, u = diagonalize(cov)
    del cov
    gc.collect()
    print("dimension", vals[0], vals[-1], round(time.monotonic() - start))
    x, y = whole(work, "dimension", records, stamp)
    h = summarize_dimension(x, y)
    v = summarize_dimension(x @ u, (y.reshape(-1, SIZE) @ u).reshape(y.shape))
    a, b = h["dimension"], v["dimension"]
    print("receiver lengths", a, b, round(time.monotonic() - start))
    del x, y
    u = np.ascontiguousarray(u[:, :b])
    gc.collect()
    x, y = whole(work, "variance", records, stamp)
    h["variance"] = variance(x[:, :a], y[:, :, :a])
    v["variance"] = variance(x @ u, (y.reshape(-1, SIZE) @ u).reshape(len(y), len(EDITS), b))
    err = float(np.max(np.abs(u.T @ u - np.eye(b))))
    if not err < 1e-9:
        raise ValueError("The learned directions are not orthonormal")
    matrix = root / "matrix.npy"
    if not matrix.exists():
        tmp = root / "matrix.partial"
        with tmp.open("wb") as file:
            np.save(file, u, allow_pickle=False)
        tmp.replace(matrix)
    elif not np.array_equal(np.load(matrix, allow_pickle=False), u):
        raise ValueError("Recovered basis changed")
    record = {
        "preparation": stamp,
        "observations": digest_inputs(work, records),
        "shape": [SIZE, b],
        "matrix": file_hash(matrix),
        "edits": list(EDITS),
        "neighbors": NEIGHBORS,
        "mutual_pairs": pairs,
        "diagonal_shift": max(0.0, 1e-10 - float(vals[0])),
        "max_gram_error": err,
        "eigen_fourier": h,
        "eigen_learned": v,
    }
    save_once(root / "receiver.json", record)
    print("fitted", digest(record), round(time.monotonic() - start))
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "--register", action="store_true", help="Record the fitted calibration parameters"
    )
    args = parser.parse_args()
    os.umask(0o077)
    record = fit(args.work)
    if args.register:
        if not FITTED.exists():
            save_once(FITTED, record)
        if load(FITTED) != record:
            raise ValueError("Registered receiver differs from the independent fit")
    print("complete", digest(record), record["shape"])


if __name__ == "__main__":
    main()
