"""Re-read only prior-study archived images with the shorter verification schedule."""

from __future__ import annotations

import argparse
import os
from functools import lru_cache
from pathlib import Path
from time import monotonic

from experiments.frontier import suite
from experiments.frontier.controls import pixel_digest
from experiments.frontier.run import digests, pixels_path, read_cache
from experiments.sd21.protocol import digest
from pilotbind.channel import Sketch
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend
from pilotbind.lite.response import features
from pilotbind.recovery.multitime import equalize, projected_scores, recover, states
from pilotbind.recovery.trellis import SignTrellis

from .engine import fingerprint_files, ready
from .protocol import REFERENCE, lock
from .response_fit import HISTORY, ROOT, N, train, unpack

STEPS = 20


def program():
    src = ROOT.parents[1] / "pilotbind/lite"
    return fingerprint_files(
        [Path(__file__), ROOT / "response_fit.py", src / "response.py", src / "backend.py"]
    )


def read_short(path, key, bundle, cache):
    x = states(path)
    frame = recover(key, x)
    if frame is None:
        return None
    sketch = cache(key.k_prng, frame.index)
    ref = sketch.reference(frame.signs)
    c = projected_scores(equalize(x, ref), sketch, frame.signs, bundle)
    if not c or c["signed"] < 5 or c["precision"] < 3:
        return None
    return features(c, x, ref).tolist()


def short_batch(b, key, folder, method, i, original):
    if method not in HISTORY or i % 4 or not 0 <= i < N:
        raise ValueError("Use a complete prior batch")
    lookup = {(r["position"], r["task"]): r for r in original}
    cache = lru_cache(maxsize=4)(lambda secret, index: Sketch(secret, index, cache=True))
    arrays = [[] for _ in range(4)]
    trace_hashes = []
    for task in suite.QUERY:
        images, full = read_cache(pixels_path(folder, "test", method, i, task), REFERENCE)
        expected = [(lookup[j, task]["query"], lookup[j, task]["trace"]) for j in range(i, i + 4)]
        if list(zip(pixel_digest(images), digests(full), strict=True)) != expected:
            raise ValueError("Mismatch in the historical release")
        short = b.verification_path(images, STEPS)
        trace_hashes.extend(digests(short))
        for j, (path, bundle) in enumerate(zip(short, b.features(images), strict=True)):
            arrays[j].append(read_short(path, key, bundle, cache))
    cache.cache_clear()
    return {"values": arrays, "traces": trace_hashes}


def file(work, method, first):
    return work / "read20" / method / f"{first:04d}.json.gz"


def prior_record(work, method, rows, i):
    d = suite.load(suite.name(work.parent / "frontier", "test", method, i))
    return d["digest"], suite.validate_record(d, method, rows[i : i + 4], REFERENCE)


def check(d, signature, method, first, original):
    if (
        d["method"] != method
        or d["first"] != first
        or d["original"] != original
        or d["signature"] != signature
        or len(d["values"]) != 4
        or len(d["traces"]) != 32
        or any(len(r) != 8 for r in d["values"])
        or d["digest"] != digest({k: v for k, v in d.items() if k != "digest"})
    ):
        raise ValueError("Invalid short inversion record")
    return d


def evaluate(work, backend, method, start, stop, signature):
    if method not in HISTORY or start % 20 or stop % 20 or not 0 <= start < stop <= N:
        raise ValueError("Use paired historical keys only")
    rows = suite.population(method, "test")
    begin = monotonic()
    for first in range(start, stop, 20):
        key = SignTrellis(suite.issuer_key(method, rows[first]))
        for i in range(first, first + 20, 4):
            original, detail = prior_record(work, method, rows, i)
            path = file(work, method, i)
            if not path.is_file():
                measured = short_batch(backend, key, work.parent / "frontier", method, i, detail)
                data = {
                    "method": method,
                    "first": i,
                    "signature": signature,
                    "original": original,
                    **measured,
                }
                suite.save_once(path, {**data, "digest": digest(data)})
            check(suite.load(path), signature, method, i, original)
            if i == start or (i + 4) % 20 == 0:
                print("short read", method, i + 4, "seconds", round(monotonic() - begin), flush=True)


def assemble(work, signature):
    blocks = []
    for method in HISTORY:
        rows = suite.population(method, "test")
        for first in range(0, N, 20):
            records = []
            for i in range(first, first + 20, 4):
                tag, _ = prior_record(work, method, rows, i)
                records.append(check(suite.load(file(work, method, i)), signature, method, i, tag))
            blocks.append(
                {
                    "method": method,
                    "first": first,
                    "batches": [d["digest"] for d in records],
                    "data": [v for d in records for v in d["values"]],
                }
            )
    record = {
        "study": REFERENCE,
        "tasks": list(suite.QUERY),
        "steps": STEPS,
        "software": signature,
        "blocks": blocks,
    }
    unpack(record)
    lock(work / "historical20.json.gz", record)
    result = train(record)
    lock(work / "response20.json", result)
    print(
        result["source"], result["model"]["fit_digest"], digest(result["model"]), result["development"]
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("method", choices=(*HISTORY, "assemble"))
    cli.add_argument("--wait", type=int, default=0)
    cli.add_argument("--first", type=int, default=0)
    cli.add_argument("--stop", type=int, default=N)
    args = cli.parse_args()
    os.umask(0o077)
    prior = args.work.parent / "frontier"
    if (
        suite.fingerprint("test") != REFERENCE
        or "check_large" not in suite.load(prior / "batch/status.json")["done"]
    ):
        raise ValueError("Use only the completed reference study")
    signature = digest({"steps": STEPS, "parent": REFERENCE, "source": program()})
    if args.method == "assemble":
        assemble(args.work, signature)
    else:
        ready(args.wait)
        evaluate(
            args.work, LiteBackend(Assets.from_env()), args.method, args.first, args.stop, signature
        )


if __name__ == "__main__":
    main()
