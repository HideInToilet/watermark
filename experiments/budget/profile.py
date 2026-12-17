"""Process-isolated CPU profile on real SD 2.1 dimensions. No diffusion models."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np

from pilotbind.channel import SIZE, Sketch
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


def once(which, seed):
    import resource

    key, i, rng, data = inputs(seed)
    if which == "dense":
        factory = Sketch
    elif which == "structured":
        from pilotbind.lite.projection import OrthogonalSketch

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
    scores = projected_scores(fused, other, with_key, data)
    read = time.perf_counter()
    fresh = reader.decode_blind(probe)
    assert not fresh["detected"] and scores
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
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["dense", "structured"])
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--one", type=int)
    args = p.parse_args()
    if args.one is not None:
        print(json.dumps(once(args.kind, args.one)))
        return
    raw = []
    for i in range(args.runs):
        cmd = [sys.executable, "-m", "experiments.budget.profile", args.kind, "--one", str(5712 + i)]
        t = time.perf_counter()
        r = json.loads(
            subprocess.check_output(
                cmd,
                text=True,
                env=dict(
                    os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
                ),
            )
        )
        r["cold_s"] = time.perf_counter() - t
        raw.append(r)
    print(
        json.dumps(
            {
                "kind": args.kind,
                "runs": raw,
                "stats": {
                    k: {
                        "mean": statistics.mean(v[k] for v in raw),
                        "p50": statistics.median(v[k] for v in raw),
                    }
                    for k in raw[0]
                    if not k.endswith("sha")
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
