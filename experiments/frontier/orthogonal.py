"""Keyed Haar transforms for the SD 2.1 suppression detector, independent of every image."""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import qr

from experiments.sd21.assets import file_hash
from experiments.sd21.protocol import hash_bytes

from .inputs import PANEL_SHA, panel
from .panels import ROOT
from .sembind_signs import N, derive
from .suite import issuer_key, load, save_once

REGISTER = ROOT / "orthogonal.json"


def identifiers():
    keys = {}
    for phase in ("dev", "null_cal", "test"):
        for row in panel()[phase]:
            key = issuer_key("suppression", row)
            keys[hash_bytes(key)] = key
    if len(keys) != 22:
        raise ValueError("Unrecognized issuer schedule")
    return keys


def haar(key, n):
    """Generate Q from an iid Gaussian square with a positive diagonal in R."""
    rng = np.random.default_rng(int.from_bytes(derive(key, b"orthogonal"), "big"))
    data = rng.standard_normal((n, n), dtype=np.float32).T
    q, r = qr(data, overwrite_a=True, mode="economic", check_finite=False)
    signs = np.sign(np.diag(r))
    if not np.abs(signs).all():
        raise ValueError("Degenerate orthogonal transform")
    del r
    q *= signs
    return q


def check(q, n):
    if q.shape != (n, n) or q.dtype != np.float32:
        raise ValueError("Bad transform shape or precision")
    # Full-sized, deterministic diagnostic vectors are separate from the study.
    x = np.random.default_rng(1).standard_normal((4, n), dtype=np.float32)
    err = np.linalg.norm((x @ q) @ q.T - x) / np.linalg.norm(x)
    if not err < 2.0e-5:
        raise ValueError("Orthogonal round trip exceeded tolerance")
    return float(err)


def write(path, key, n):
    q = haar(key, n)
    check(q, n)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        np.save(f, q, allow_pickle=False)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


@lru_cache(maxsize=12)
def matrix(key):
    record = load(REGISTER)
    name = hash_bytes(key)
    if record["panel"] != PANEL_SHA or record["n"] != N:
        raise ValueError("Unrecognized transform registry")
    path = Path(os.environ["PILOTBIND_ORTHOGONAL"]) / f"{name}.npy"
    if record["matrices"][name] != file_hash(path)["sha256"]:
        raise ValueError("Changed rotation")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(exist_ok=True, parents=True)
    hashes = {}
    start = time.monotonic()
    for name, key in identifiers().items():
        path = args.out / (name + ".npy")
        if path.exists():
            previous = path.with_suffix(".sha256")
            if not previous.exists() or previous.read_text().strip() != file_hash(path)["sha256"]:
                raise ValueError("Cannot reuse an unverified basis")
            hashes[name] = previous.read_text().strip()
        else:
            write(path, key, N)
            hashes[name] = file_hash(path)["sha256"]
            with path.with_suffix(".sha256").open("x", encoding="ascii") as f:
                f.write(hashes[name] + "\n")
        err = check(np.load(path, mmap_mode="r", allow_pickle=False), N)
        print("basis", len(hashes), f"{err:.3g}", round(time.monotonic() - start), flush=True)
    spec = {"n": N, "panel": PANEL_SHA, "matrices": hashes}
    target = args.out / "orthogonal.json"
    if not target.exists():
        save_once(target, spec)
    if load(target) != spec:
        raise ValueError("Transform registry mismatch")
    print("complete", len(hashes))


if __name__ == "__main__":
    main()
