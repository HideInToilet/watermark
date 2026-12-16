"""Numerical coverage study with the actual blind decoder. No images or model inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np

from pilotbind.carrier import BlindGSPP, latent_to_dct
from pilotbind.channel import SIZE, WEIGHTS, Sketch
from pilotbind.decision import Policy, pilot_failure

SEED = 2026121615
LEVELS = (0.85, 0.60, 0.35, 0.25)
POLICY = Path(__file__).resolve().parents[1] / "pilotbind" / "policy.json"


def vectors(cosines):
    """Exact cosines at fixed width, with independent projections per local cell."""
    source = {k: np.array([1.0, 0.0]) for k in cosines}
    query = {k: np.array([v, math.sqrt(1.0 - v * v)]) for k, v in cosines.items()}
    for bundle in (source, query):
        bundle["local_grid"] = np.tile(bundle["local_grid"], (16, 1))
    return source, query


def counts(values):
    rows = np.array(values, dtype=np.float64).reshape(-1, 3)
    errors, base, adjusted = rows.T
    return {
        "n": len(rows),
        "before": int(np.count_nonzero(abs(errors) <= 1.96 * base)),
        "after": int(np.count_nonzero(abs(errors) <= 1.96 * adjusted)),
        "below_before": int(np.count_nonzero(errors < -1.96 * base)),
        "below_after": int(np.count_nonzero(errors < -1.96 * adjusted)),
        "sum_error": round(float(errors.sum()), 10),
        "sum_squared_error": round(float(errors @ errors), 10),
    }


def run(n, keys, threshold):
    if n < 1 or keys < 1 or 2 * n > 2**32:
        raise ValueError("Positive keys and valid disjoint index ranges required")
    scenarios = {
        "similar": {"sscd": 0.85, "dinov2": 0.90, "local_grid": 0.80, "phys_lf": 0.95},
        "boundary": {k: threshold for k in WEIGHTS},
    }
    results = []
    for kid in range(keys):
        entropy = hashlib.sha256(f"pilotbind-coverage-v1/{SEED}/{kid}".encode()).digest()
        key = BlindGSPP.keygen("coverage-only", entropy)
        rng = np.random.default_rng([SEED, kid])
        for group, (case, corr) in enumerate(scenarios.items()):
            source, query = vectors(corr)
            truth = {**corr, "pooled": sum(WEIGHTS[k] * corr[k] for k in corr)}
            outcomes = {level: Counter() for level in LEVELS}
            failures = Counter()
            data = {level: {k: [] for k in truth} for level in LEVELS}
            for j in range(n):
                index = j + n * group
                written = key.encode_signs(index, rng)[0]
                release = latent_to_dct(Sketch(key.k_prng, index).embed(written, source))
                noise = rng.standard_normal(SIZE)
                # All signal levels share the release and the noise vector.
                for level in LEVELS:
                    w = level * release + math.sqrt(1.0 - level * level) * noise
                    decoded = key.decode_blind(w)
                    if not decoded["detected"]:
                        outcomes[level]["no_sign"] += 1
                        continue
                    inferred = int(decoded["index_hat"])
                    read = Sketch(key.k_prng, inferred).observe(w, decoded["sigma_hat"], query)
                    if inferred != index:
                        outcomes[level]["wrong_index"] += 1
                    elif not read.scores:
                        outcomes[level]["no_score"] += 1
                    else:
                        outcomes[level]["scored"] += 1
                        failures[level] += int(pilot_failure(read) is not None)
                        for k, target in truth.items():
                            data[level][k].append(
                                (read.scores[k] - target, read.se(k, 0.0), read.se(k, target))
                            )
            for level in LEVELS:
                if sum(outcomes[level].values()) != n:
                    raise RuntimeError("Lost a trial")
                results.append(
                    {
                        "key": kid,
                        "case": case,
                        "signal": level,
                        "truth": truth,
                        "trials": n,
                        "outcomes": dict(outcomes[level]),
                        "pilot_vetoes": failures[level],
                        "coverage": {k: counts(v) for k, v in data[level].items()},
                    }
                )
            print("completed", kid, case, flush=True)
    return {
        "seed": SEED,
        "per_key": n,
        "keys": keys,
        "levels": LEVELS,
        "versions": {name: version(name) for name in ("numpy", "scipy", "ldpc")},
        "results": results,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keys", type=int, default=8)
    p.add_argument("--n", type=int, default=512)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output path")
    doc = run(args.n, args.keys, Policy.load(POLICY).pooled_min)
    doc["policy_sha256"] = hashlib.sha256(POLICY.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(doc, allow_nan=False, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
