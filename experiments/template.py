"""Moments of the reconstructed four-channel template under blinded synthetic readout."""

from __future__ import annotations

import argparse
import hashlib
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr, ndtri_exp, roots_hermitenorm

from pilotbind.carrier import BlindGSPP, latent_to_dct
from pilotbind.channel import GAMMA, SIZE, WEIGHTS, Sketch
from pilotbind.trajectory import SHELLS, WINDOWS

from .coverage import LEVELS, vectors
from .sd21.archive import require
from .sd21.replay import as_json, publish

SEED = 2026121702
KEYS = 8
TRIALS = 256
MASKS = [np.tile(mask, 4) for mask in SHELLS]


def half(x):
    """Unclipped half-normal quantile using log survival probabilities."""
    return -ndtri_exp(log_ndtr(-x) - math.log(2.0))


def predicted(epsilon, order=64):
    """Population expectations before conditioning on decoder success."""
    x, weights = roots_hermitenorm(order)
    weights /= math.sqrt(2 * math.pi)
    h = half(x)
    kappa = float(weights @ (h * x))
    eta = 1.0 - epsilon
    rows = []
    for window, mask in zip(WINDOWS, MASKS, strict=True):
        n = int(mask.sum())
        gammas = np.unique(GAMMA[mask])
        require(len(gammas) == 1 and mask[: SIZE // 2].sum() == n // 2, "Mixed channel populations")
        gamma = float(gammas[0])
        scale = math.sqrt(1 - gamma**2)
        cross = float((weights * h) @ half(scale * x[:, None] + gamma * x[None, :]) @ weights)
        rows.append(
            {
                "window": list(window),
                "gamma": gamma,
                "coordinates": n,
                "cosine_mean": eta,
                "cosine_variance": (6 * epsilon - 4 * epsilon**2) / (n + 2),
                "release_cross_moment": eta * cross,
            }
        )
    return {
        "flip_probability": epsilon,
        "half_normal_cross_moment": kappa,
        "windows": rows,
        "signed_gain": {
            str(lam): lam * eta * kappa / math.sqrt(1 - (lam * eta) ** 2 * 2 / math.pi)
            for lam in LEVELS
        },
    }


def gain(pilot, signed, mask):
    """Estimate the *unclamped* gain in one trajectory window before band selection."""
    p = pilot[mask]
    y = signed[mask]
    scale = math.sqrt(1.0 - GAMMA[mask][0] ** 2)
    u = (y - y.mean()) / (y.std() + 1.0e-12)
    return float(u @ p / (p @ p) / scale)


def alignment(template, draft):
    return np.array([float(template[m] @ draft[m] / (template[m] @ template[m])) for m in MASKS])


def sample(job):
    kid, n = job
    key = BlindGSPP.keygen(
        "template-only", hashlib.sha256(f"pilotbind-template-v1/{SEED}/{kid}".encode()).digest()
    )
    rng = np.random.default_rng([SEED, kid])
    source, _ = vectors({k: 1.0 for k in WEIGHTS})
    alignment_rows, cross_rows = [], []
    stats = {s: Counter() for s in LEVELS}
    moments = {s: [] for s in LEVELS}
    conditional = {s: [] for s in LEVELS}
    for index in range(n):
        signs, reference, payload = key.encode_signs(index, rng)
        sketch = Sketch(key.k_prng, index)
        template = sketch.reference(reference)
        draft = sketch.reference(signs)
        release = latent_to_dct(sketch.embed(signs, source))
        cosine = alignment(template, draft)
        alignment_rows.append(cosine)
        cross_rows.append([np.mean(template[m] * release[m]) for m in MASKS])
        noise = rng.standard_normal(SIZE)
        for level in LEVELS:
            observation = level * release + math.sqrt(1 - level**2) * noise
            decoded = key.decode_blind(observation)
            # Reference measurements are collected for all trials after blind decoding.
            signed = reference * observation
            gains = [gain(sketch.pilot, signed, m) for m in MASKS]
            moments[level].append(gains)
            if not decoded["detected"]:
                stats[level]["no_sign"] += 1
            elif decoded["index_hat"] != index:
                stats[level]["wrong_index"] += 1
            elif not np.array_equal(decoded["prc_payload_hat"], payload):
                stats[level]["correct_index_other_payload"] += 1
            else:
                reader = Sketch(key.k_prng, int(decoded["index_hat"]))
                reconstructed = reader.reference(decoded["sigma_hat"])
                require(np.array_equal(reconstructed, template), "Decoded template changed")
                stats[level]["full_payload"] += 1
                conditional[level].append(alignment(reconstructed, draft))
    levels = {}
    for s in LEVELS:
        require(sum(stats[s].values()) == n, "Lost a template observation")
        levels[str(s)] = {
            "outcomes": dict(stats[s]),
            "reference_gain_mean": np.mean(moments[s], axis=0).tolist(),
            "recovered_cosine_sum": np.asarray(conditional[s]).reshape(-1, 4).sum(axis=0).tolist(),
        }
    return {
        "key": kid,
        "n": n,
        "epsilon": key.noise_rate,
        "cosine_mean": np.mean(alignment_rows, axis=0).tolist(),
        "cosine_second_moment": np.mean(np.square(alignment_rows), axis=0).tolist(),
        "release_cross_moment": np.mean(cross_rows, axis=0).tolist(),
        "levels": levels,
    }


def summarize(blocks):
    n = sum(r["n"] for r in blocks)
    require(
        len({r["key"] for r in blocks}) == len(blocks)
        and len({r["epsilon"] for r in blocks}) == 1
        and len({r["n"] for r in blocks}) == 1,
        "Unpaired template trials",
    )
    levels = {}
    for level in map(str, LEVELS):
        rows = [b["levels"][level] for b in blocks]
        outcomes = Counter()
        for block, row in zip(blocks, rows, strict=True):
            require(sum(row["outcomes"].values()) == block["n"], "Missing readouts")
            outcomes.update(row["outcomes"])
        full = outcomes["full_payload"]
        recovered = np.sum([r["recovered_cosine_sum"] for r in rows], axis=0)
        levels[level] = {
            "outcomes": dict(outcomes),
            "recovered_cosine_mean": (recovered / full).tolist() if full else None,
            "reference_gain_mean": np.mean([r["reference_gain_mean"] for r in rows], axis=0).tolist(),
        }
    cosine = np.mean([r["cosine_mean"] for r in blocks], axis=0)
    square = np.mean([r["cosine_second_moment"] for r in blocks], axis=0)
    return {
        "seed": SEED,
        "independent_releases": n,
        "readouts": n * len(LEVELS),
        "model": predicted(blocks[0]["epsilon"]),
        "cosine_mean": cosine.tolist(),
        "cosine_variance": ((square - cosine**2) * n / (n - 1)).tolist(),
        "release_cross_moment": np.mean([r["release_cross_moment"] for r in blocks], axis=0).tolist(),
        "levels": levels,
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.workers < 1 or args.out.exists():
        cli.error("Choose positive workers and a new output directory")
    jobs = [(i, TRIALS) for i in range(KEYS)]
    if args.workers == 1:
        blocks = list(map(sample, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, KEYS)) as pool:
            blocks = list(pool.map(sample, jobs))
    publish(
        {"blocks.json": as_json(blocks), "summary.json": as_json(summarize(blocks))}, args.out, False
    )


if __name__ == "__main__":
    main()
