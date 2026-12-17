"""Process-isolated CPU profile on real SD 2.1 dimensions. No diffusion models."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from itertools import permutations

import numpy as np

from pilotbind.channel import BANDS, SIZE, WEIGHTS, Band, Sketch
from pilotbind.descriptors import unit
from pilotbind.recovery.multitime import equalize, projected_scores
from pilotbind.recovery.trellis import SignTrellis


def inputs(seed):
    rng = np.random.default_rng(seed)
    key = SignTrellis(rng.bytes(32))
    i = int(rng.integers(0, 2**32))
    views = {
        "sscd": unit(rng.normal(size=512)),
        "dinov2": unit(rng.normal(size=256), center=True),
        "local_grid": unit(rng.normal(size=(16, 128)), center=True),
        "phys_lf": unit(rng.normal(size=256), center=True),
    }
    return key, i, rng, views


def direct_scores(estimate, sketch, signs, data):
    """Seven decision inputs via the explicit per-feature projection, without rank diagnostics."""
    if (
        estimate.shape != (SIZE,)
        or not np.isfinite(estimate).all()
        or signs.shape != (SIZE,)
        or not np.all(np.abs(signs) == 1)
    ):
        raise ValueError("Invalid direct score inputs")
    bands = []
    operator = np.zeros(SIZE)
    for _, mask, gamma in BANDS:
        p = sketch.pilot[mask]
        w = signs[mask] * estimate[mask]
        u = (w - w.mean()) / (w.std() + 1e-12)
        ss = float(p @ p)
        beta = float(u @ p) / ss
        residual = u - beta * p
        band = Band(
            len(p),
            gamma,
            0.0,
            beta * math.sqrt(ss),
            max(beta / math.sqrt(1.0 - gamma**2), 0.0),
            max(float(np.mean(residual**2)), 1e-4),
        )
        bands.append(band)
        if band.active:
            operator[mask] = residual * (band.gain * gamma / band.residual)
    total = sum(b.information for b in bands)
    if total < 1e-4:
        return {}
    operator /= total
    components, _, mix = sketch._project(data, WEIGHTS)
    out = {k: float(operator @ v) / math.sqrt(WEIGHTS[k]) for k, v in components.items()}
    out.update(
        pooled=float(operator @ mix),
        precision=math.sqrt(total),
        signed=sum(b.signed_z * math.sqrt(b.n / SIZE) for b in bands),
    )
    return out


def once(which, seed):
    import resource

    key, i, rng, data = inputs(seed)
    from pilotbind.lite.codec import scores as adjoint_scores
    from pilotbind.lite.projection import OrthogonalSketch

    if which == "dense":
        factory = Sketch
    elif which in ("structured", "adjoint"):
        factory = OrthogonalSketch
    else:
        raise ValueError("Unknown projection")
    begin = time.perf_counter()
    with_key = key.encode_signs(i, rng)[0]
    after_tag = time.perf_counter()
    sketch = factory(key.k_prng, i, cache=True)
    z0 = sketch.draft(with_key)
    draft = time.perf_counter()
    z = sketch.embed(with_key, data)
    sign = time.perf_counter()
    from pilotbind.carrier import latent_to_dct

    x = latent_to_dct(z).reshape(4, -1)
    views = np.stack([x + s * rng.normal(size=x.shape) for s in (1.8, 1.3, 1.0, 0.9, 0.8)])
    reader = SignTrellis(rng.bytes(32))
    probe = rng.normal(size=SIZE)
    start = time.perf_counter()
    key.decode_blind(views[-1].ravel())
    decode = time.perf_counter()
    other = factory(key.k_prng, i, cache=True)
    fused = equalize(views, other.reference(with_key))
    eq = time.perf_counter()
    if which == "adjoint":
        scores = adjoint_scores(fused, other, with_key, data, 1.0)
    elif which == "structured":
        scores = direct_scores(fused, other, with_key, data)
    else:
        scores = projected_scores(fused, other, with_key, data)
    read = time.perf_counter()
    fresh = reader.decode_blind(probe)
    if fresh["detected"] or not scores:
        raise ValueError("Unexpected blind control result")
    return {
        "tag_ms": (after_tag - begin) * 1e3,
        "draft_ms": (draft - after_tag) * 1e3,
        "embed_ms": (sign - draft) * 1e3,
        "decode_ms": (decode - start) * 1e3,
        "equalizer_ms": (eq - decode) * 1e3,
        "content_ms": (read - eq) * 1e3,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "input_sha": hashlib.sha256(z0.tobytes()).hexdigest(),
        "output_sha": hashlib.sha256(z.tobytes()).hexdigest(),
        "scores": scores,
    }


KINDS = ("dense", "structured", "adjoint")


def trial(kind, seed):
    cmd = [sys.executable, "-m", "experiments.budget.profile", kind, "--one", str(seed)]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    t = time.perf_counter()
    r = json.loads(subprocess.check_output(cmd, text=True, env=env))
    r["cold_s"] = time.perf_counter() - t
    r["seed"] = seed
    r["kernel_ms"] = sum(value for k, value in r.items() if k.endswith("_ms"))
    return r


def agreement(sample):
    """Dense and structured change the channel. Only the two structured readers are equivalent."""
    if (
        len({r["input_sha"] for r in sample.values()}) != 1
        or len({r["seed"] for r in sample.values()}) != 1
    ):
        raise ValueError("Unpaired inputs")
    a, b = sample["structured"], sample["adjoint"]
    if a["output_sha"] != b["output_sha"] or set(a["scores"]) != set(b["scores"]):
        raise ValueError("Unpaired structured outputs")
    error = max(abs(x - b["scores"][k]) for k, x in a["scores"].items())
    if not np.isfinite(error) or error > 5e-12:
        raise ValueError("Adjoint differs from the explicit projection")
    return error


def summary(kind, raw):
    return {
        "kind": kind,
        "runs": raw,
        "stats": {
            k: {"mean": statistics.mean(v[k] for v in raw), "p50": statistics.median(v[k] for v in raw)}
            for k in raw[0]
            if k.endswith(("_ms", "_mib", "_s"))
        },
    }


def profile(kind, runs):
    if kind not in (*KINDS, "all") or runs < 1:
        raise ValueError("Specify at least one run of a supported kernel")
    if kind != "all":
        return summary(kind, [trial(kind, 5712 + i) for i in range(runs)])
    orders = list(permutations(KINDS))
    if runs % len(orders):
        raise ValueError("Use complete cycles of six permutations")
    results = {k: [] for k in KINDS}
    errors = []
    for i in range(runs):
        order = orders[i % len(orders)]
        samples = {k: trial(k, 5712 + i) for k in order}
        errors.append(agreement(samples))
        for k, r in samples.items():
            r["order"] = order.index(k)
            results[k].append(r)
    return {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": sys.platform,
            "threads": 1,
        },
        "max_abs_error": max(errors),
        "profiles": {k: summary(k, v) for k, v in results.items()},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=(*KINDS, "all"))
    p.add_argument("--runs", type=int)
    p.add_argument("--one", type=int)
    args = p.parse_args()
    if args.one is not None:
        output = once(args.kind, args.one)
    else:
        n = args.runs if args.runs is not None else (12 if args.kind == "all" else 5)
        output = profile(args.kind, n)
    print(json.dumps(output, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
