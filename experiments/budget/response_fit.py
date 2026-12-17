"""Fit a low-dimensional readout using only the earlier paired research panel."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import asdict
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from experiments.frontier import suite
from experiments.frontier.controls import pixel_digest
from experiments.frontier.run import digests, pixels_path, read_cache
from experiments.sd21.protocol import digest
from pilotbind.channel import Sketch
from pilotbind.lite.response import WIDTH, LinearResponse, features
from pilotbind.recovery.multitime import recover, states
from pilotbind.recovery.trellis import SignTrellis
from pilotbind.recovery.verified import READ_WEIGHTS

from .protocol import REFERENCE, lock

HISTORY = ("pilotbind", "pilotbind_2p")
ROOT = Path(__file__).resolve().parent
HISTORICAL = ROOT.parents[1] / "evidence/budget/response.json.gz"
COEFFICIENTS = ROOT / "response.json"
PENALTY = 2.0
REWRITE_WEIGHT = 3.0
FOLDS = 5
N = 500
ISSUER = lru_cache(maxsize=2)(SignTrellis)


def read_example(path, raw, key):
    """No edit name, expected ID or clean image appears in a measurement."""
    x = states(path)
    frame = recover(key, x)
    if (None if frame is None else frame.index) != raw["index_hat"]:
        raise ValueError("Cached and independently recovered identifiers differ")
    if frame is None or not raw["fused"]:
        return None
    c = raw["fused"]
    if c["signed"] < 5 or c["precision"] < 3:
        return None
    reference = Sketch(key.k_prng, frame.index).reference(frame.signs)
    return features(c, x, reference).tolist()


def extract_key(job):
    work, method, start = job
    if method not in HISTORY or start % 20 or not 0 <= start < N:
        raise ValueError("Unknown historical block")
    rows = suite.population(method, "test")
    key = ISSUER(suite.issuer_key(method, rows[start]))
    signed = []
    payload = []
    for i in range(start, start + 20, 4):
        group = rows[i : i + 4]
        record = suite.load(suite.name(work, "test", method, i))
        original = suite.validate_record(record, method, group, REFERENCE)
        signed.append(record["digest"])
        lookup = {(r["position"], r["task"]): r for r in original}
        arrays = [[] for _ in group]
        for task in suite.QUERY:
            image, path = read_cache(pixels_path(work, "test", method, i, task), REFERENCE)
            for j, (trace, ph, th) in enumerate(
                zip(path, pixel_digest(image), digests(path), strict=True)
            ):
                v = lookup[i + j, task]
                if (ph, th) != (v["query"], v["trace"]):
                    raise ValueError("Mismatched image or trace")
                arrays[j].append(read_example(trace, v["raw"], key))
        payload.extend(arrays)
    return {"method": method, "first": start, "batches": signed, "data": payload}


def extract(work, workers):
    if suite.fingerprint("test") != REFERENCE or work.resolve().name != "frontier":
        raise ValueError("Expected the original study")
    done = suite.load(work / "batch/status.json")["done"]
    if "check_large" not in done:
        raise ValueError("Historical panel not yet verified")
    jobs = [(work, m, j) for m in HISTORY for j in range(0, N, 20)]
    blocks = []
    with Pool(workers) as pool:
        for item in pool.imap(extract_key, jobs):
            blocks.append(item)
            print("extracted", item["method"], item["first"], flush=True)
    return {"study": REFERENCE, "tasks": list(suite.QUERY), "blocks": blocks}


def unpack(record):
    if (
        record["study"] != REFERENCE
        or record["tasks"] != list(suite.QUERY)
        or [(s["method"], s["first"]) for s in record["blocks"]]
        != [(m, j) for m in HISTORY for j in range(0, N, 20)]
    ):
        raise ValueError("Unexpected response panel")
    x, y, usable, fold = [], [], [], []
    for block in record["blocks"]:
        if (
            len(block["batches"]) != 5
            or any(len(v) != 64 for v in block["batches"])
            or len(block["data"]) != 20
        ):
            raise ValueError("Invalid historical observations")
        for source in block["data"]:
            for t, z in zip(suite.QUERY, source, strict=True):
                if z is not None and (len(z) != WIDTH or not np.isfinite(z).all()):
                    raise ValueError("Bad pilot response")
                x.append(z or [0.0] * WIDTH)
                y.append(t in suite.BENIGN)
                usable.append(z is not None)
                fold.append(block["first"] // 20 % FOLDS)
    return tuple(np.array(v) for v in (x, y, usable, fold))


def fit(x, y, provenance):
    """Fixed ridge, threefold loss for either rewrite and an unpenalized intercept."""
    if (
        x.shape != (len(y), WIDTH)
        or not np.isfinite(x).all()
        or y.ndim != 1
        or y.dtype != np.bool_
        or not y.any()
        or y.all()
    ):
        raise ValueError("Expected finite vectors and two classes")
    avg, sd = x.mean(0), x.std(0).clip(1e-3)
    z = np.column_stack(((x - avg) / sd, np.ones(len(x))))
    w = np.where(y, 1.0, REWRITE_WEIGHT)
    labels = y.astype(float)

    def loss(beta):
        eta = z @ beta
        value = float(
            w @ (np.logaddexp(0.0, eta) - labels * eta) + 0.5 * PENALTY * (beta[:-1] @ beta[:-1])
        )
        grad = z.T @ (w * (expit(eta) - labels))
        grad[:-1] += PENALTY * beta[:-1]
        return value, grad

    result = minimize(
        loss, np.zeros(WIDTH + 1), jac=True, method="L-BFGS-B", options={"maxiter": 1000, "ftol": 1e-11}
    )
    if not result.success:
        raise ValueError(result.message)
    weights = result.x[:-1] / sd
    return LinearResponse(tuple(map(float, weights)), float(result.x[-1] - avg @ weights), provenance)


def model_from_dict(raw):
    if set(raw) != {"weights", "intercept", "fit_digest"}:
        raise ValueError("Unexpected linear response model")
    return LinearResponse(tuple(raw["weights"]), raw["intercept"], raw["fit_digest"])


def summarize(yes):
    z = yes.reshape(N, len(suite.QUERY))
    return {
        "all_safe": int((z[:, :6].all(1) & ~z[:, 6:].any(1)).sum()),
        "clean": int(z[:, 0].sum()),
        "edits": int(z[:, 1:6].sum()),
        "rewrite": int(z[:, 6:].sum()),
    }


def train(record):
    x, y, usable, fold = unpack(record)
    source = digest({"observations": digest(record), "ridge": PENALTY, "cost": REWRITE_WEIGHT})
    margin = np.zeros(len(x))
    for i in range(FOLDS):
        used = usable & (fold != i)
        model = fit(x[used], y[used], source)
        margin[fold == i] = x[fold == i] @ model.weights + model.intercept
    predictor = fit(x[usable], y[usable], source)
    agreement = np.array([math.fsum(v[:4] * READ_WEIGHTS) for v in x])
    rules = {
        "fixed57": usable & (agreement >= 0.57),
        "floor35": usable & (agreement >= 0.35),
        "response35": usable & (agreement >= 0.35) & (margin >= 0),
    }
    summary = {
        mode: {m: summarize(part) for m, part in zip(HISTORY, np.split(values, 2), strict=True)}
        for mode, values in rules.items()
    }
    return {
        "source": digest(record),
        "query_count": len(x),
        "eligible": int(usable.sum()),
        "ridge": PENALTY,
        "rewrite_weight": REWRITE_WEIGHT,
        "folds": FOLDS,
        "development": summary,
        "model": asdict(predictor),
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--extract", type=Path, help="Verified historical run directory")
    cli.add_argument("--archive", type=Path, default=HISTORICAL)
    cli.add_argument("--out", type=Path, default=COEFFICIENTS)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = cli.parse_args()
    os.umask(0o077)
    if args.extract:
        lock(args.archive, extract(args.extract, args.workers))
    record = suite.load(args.archive)
    result = train(record)
    if args.out.exists():
        expected = suite.load(args.out)
        a, b = model_from_dict(result.pop("model")), model_from_dict(expected.pop("model"))
        if (
            result != expected
            or a.fit_digest != b.fit_digest
            or not np.allclose(
                (*a.weights, a.intercept), (*b.weights, b.intercept), rtol=1e-5, atol=1e-5
            )
        ):
            raise ValueError("Calibration did not reproduce")
    else:
        lock(args.out, result)
    print("Verified", result["source"], result["eligible"], result["development"])


if __name__ == "__main__":
    main()
