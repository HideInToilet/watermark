"""Reconstruct the four-band pilot experiment from prior benign observations only."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from experiments.frontier import suite
from experiments.frontier.controls import pixel_digest
from experiments.frontier.run import digests, pixels_path, read_cache
from pilotbind.channel import RADIUS, Sketch
from pilotbind.recovery.multitime import equalize, recover, states
from pilotbind.recovery.trellis import SignTrellis

from .protocol import REFERENCE
from .shaping import ALLOCATED, BASE, PROTECTED, SHORT

# Mean squared channel correlations across 2,999 measured clean/edit queries.
CORRELATION2 = (0.45994357, 0.44000373, 0.42387413, 0.43203067)
COST = np.array([2.0, 1.4, 1.0, 0.92])
COUNTS = np.histogram(RADIUS, [PROTECTED.core, 24, 40, 65, math.inf])[0]
LOW, HIGH = 0.02, 0.36


def measure(folder):
    if folder.name != "frontier" or suite.fingerprint("test") != REFERENCE:
        raise ValueError("Use the original study directory")
    if "check_large" not in suite.load(folder / "batch/status.json")["done"]:
        raise ValueError("Unverified panel")
    method = "pilotbind"
    rows = suite.population(method, "test")
    values = []
    bands = [
        (RADIUS[:4096] >= a) & (RADIUS[:4096] < b)
        for a, b in ((12, 24), (24, 40), (40, 65), (65, math.inf))
    ]
    for i in range(0, len(rows), 4):
        record = suite.load(suite.name(folder, "test", method, i))
        obs = suite.validate_record(record, method, rows[i : i + 4], REFERENCE)
        lookup = {(r["position"], r["task"]): r for r in obs}
        key = SignTrellis(suite.issuer_key(method, rows[i]))
        for task in suite.BENIGN:
            images, paths = read_cache(pixels_path(folder, "test", method, i, task), REFERENCE)
            for j, (x, ph, th) in enumerate(
                zip(paths, pixel_digest(images), digests(paths), strict=True)
            ):
                item = lookup[i + j, task]
                if (ph, th) != (item["query"], item["trace"]):
                    raise ValueError("Changed calibration observation")
                if item["raw"]["index_hat"] is None or not item["raw"]["fused"]:
                    continue
                z = states(x)
                frame = recover(key, z)
                if frame is None or frame.index != item["raw"]["index_hat"]:
                    raise ValueError("Changed blind frame")
                ref = Sketch(key.k_prng, frame.index).reference(frame.signs)
                y = equalize(z, ref).reshape(4, 4096)
                correlations = []
                for mask in bands:
                    u, v = y[:, mask], ref.reshape(4, 4096)[:, mask]
                    scale = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
                    val = np.mean(np.sum(u * v, axis=1) / np.maximum(1e-8, scale))
                    correlations.append(np.round(val, 6))
                values.append(correlations)
        if (i + 4) % 100 == 0:
            print("reconstructed", i + 4, flush=True)
    if len(values) != 2999:
        raise ValueError("Unexpected historical support")
    return tuple(np.round(np.mean(np.square(values), axis=0), 8))


def cost(power):
    return float((COUNTS * COST) @ (1 - np.sqrt(1 - power)))


def objective(power, q):
    return float(COUNTS @ (q * power / (1 - q + q * power)))


def marginal(power, q):
    return 2 * np.sqrt(1 - power) * q * (1 - q) / (COST * (1 - q + q * power) ** 2)


def allocate(q=CORRELATION2):
    """Equalize marginal return per unit cost on all coordinates away from their bounds."""
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.all((q > 0) & (q < 1)):
        raise ValueError("Expected four squared correlations in (0,1)")
    initial = np.square(np.asarray(BASE) * SHORT.strength)
    low, high = marginal(LOW, q), marginal(HIGH, q)

    def power(price):
        def solve(i):
            if low[i] <= price:
                return LOW
            if high[i] >= price:
                return HIGH
            return brentq(lambda t: marginal(t, q)[i] - price, LOW, HIGH)

        return np.array([solve(i) for i in range(len(q))])

    level = brentq(lambda v: cost(power(v)) - cost(initial), 0, max(low))
    return power(level)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--historical", type=Path)
    args = cli.parse_args()
    if args.historical and measure(args.historical) != CORRELATION2:
        raise ValueError("Changed four-band response")
    q = np.asarray(CORRELATION2)
    initial = np.square(np.asarray(PROTECTED.levels) * SHORT.strength)
    result = allocate(q)
    if tuple(np.round(np.sqrt(result), 3)) != ALLOCATED.levels or PROTECTED.core != ALLOCATED.core:
        raise ValueError("Different allocation schedule")
    print("verified", COUNTS, ALLOCATED.levels)
    for name, profile in (
        ("initial", initial),
        ("continuous", result),
        ("rounded", np.square(ALLOCATED.levels)),
    ):
        print(name, "cost", round(cost(profile), 3), "objective", round(objective(profile, q), 3))


if __name__ == "__main__":
    main()
