"""Numerical coverage study with the actual blind decoder. No images or model inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np

from pilotbind.carrier import BlindGSPP, latent_to_dct
from pilotbind.channel import SIZE, WEIGHTS, Sketch
from pilotbind.decision import Policy, pilot_failure

SEED = 2026121615
LEVELS = (0.85, 0.60, 0.35, 0.25)
ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "evidence" / "pilot-policy.json"
SELECTED_POLICY = ROOT / "pilotbind" / "policy.json"
SELECTED_START = 8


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


def run(n, keys, threshold, start_key=0):
    if n < 1 or keys < 1 or 2 * n > 2**32:
        raise ValueError("Positive keys and valid disjoint index ranges required")
    scenarios = {
        "similar": {"sscd": 0.85, "dinov2": 0.90, "local_grid": 0.80, "phys_lf": 0.95},
        "boundary": {k: threshold for k in WEIGHTS},
    }
    results = []
    for kid in range(start_key, start_key + keys):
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


def run_one(job):
    n, kid, threshold, fingerprint, work = job
    path = work / f"key-{kid:04d}.json" if work else None
    if path and path.is_file():
        cached = json.loads(path.read_bytes())
        if (
            cached["fingerprint"] != fingerprint
            or cached["key"] != kid
            or cached["per_key"] != n
            or cached["digest"]
            != hashlib.sha256(json.dumps(cached["block"], sort_keys=True).encode()).hexdigest()
        ):
            raise ValueError("Incompatible coverage checkpoint")
        return cached["block"]
    block = run(n, 1, threshold, start_key=kid)
    if path:
        digest = hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()
        payload = {
            "fingerprint": fingerprint,
            "key": kid,
            "per_key": n,
            "block": block,
            "digest": digest,
        }
        temp = path.with_suffix(".tmp")
        temp.write_bytes(json.dumps(payload, sort_keys=True, allow_nan=False).encode())
        temp.replace(path)
    return block


def run_batched(n, keys, workers, work=None, *, selected=False):
    if min(n, keys, workers) < 1 or n * 2 > 2**32:
        raise ValueError("Invalid simulation size")
    if work:
        work.mkdir(parents=True, exist_ok=True)
    versions = {name: version(name) for name in ("numpy", "scipy", "ldpc")}
    content = hashlib.sha256(json.dumps(versions, sort_keys=True).encode())
    record = SELECTED_POLICY if selected else POLICY
    start = SELECTED_START if selected else 0
    for path in [Path(__file__), record, *sorted((ROOT / "pilotbind").glob("*.py"))]:
        content.update(path.read_bytes().replace(b"\r\n", b"\n"))
    policy = Policy.load(record)
    if policy.instance_only:
        raise ValueError("This study requires the four-descriptor channel")
    jobs = [
        (n, kid, policy.pooled_min, content.hexdigest(), work) for kid in range(start, start + keys)
    ]
    if workers == 1:
        batches = list(map(run_one, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(keys, workers)) as pool:
            batches = list(pool.map(run_one, jobs))
    rows = [r for batch in batches for r in batch["results"]]
    if len(rows) != keys * 2 * len(LEVELS):
        raise ValueError("Incomplete coverage output")
    return {**batches[0], "keys": keys, "results": rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keys", type=int, default=8)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--work", type=Path, help="Directory for resumable per-key checkpoints")
    p.add_argument(
        "--selected",
        action="store_true",
        help="use the shipped calibration and a fresh stream of key IDs starting at eight",
    )
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output path")
    doc = run_batched(args.n, args.keys, args.workers, args.work, selected=args.selected)
    record = SELECTED_POLICY if args.selected else POLICY
    doc["policy_sha256"] = hashlib.sha256(record.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(doc, allow_nan=False, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
