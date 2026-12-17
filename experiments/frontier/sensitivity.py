"""Paired VAE-100 re-reading on the first eight signed sources, with unchanged pixels."""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.sd21.idle import reserve
from experiments.sd21.protocol import digest
from pilotbind.images import Assets, Backend
from pilotbind.recovery.inversion import Inverter
from pilotbind.trajectory import STEPS

from .archive import compare_shared, decision, exact_file, identifier
from .controls import BATCH, pixel_digest
from .outcomes import MODES, tasks
from .points import verify
from .recover import save
from .report import encode
from .run import configure, digests, measure, path_array, pixels_path, read_cache
from .study import require_points
from .suite import (
    DERIVED,
    FAMILY,
    QUERY,
    can_identify,
    family,
    fingerprint,
    issuer_key,
    load,
    make_record,
    name,
    needs_dino,
    origin,
    population,
    save_once,
    tasks_for,
    validate_record,
)

STOP = 8
ITERATIONS = 100
TRACE_METHODS = tuple(m for m in FAMILY if FAMILY[m] != "semantic")
EMITTERS = tuple(m for m in TRACE_METHODS if m not in DERIVED)


def blocks(method):
    table = population(method, "test")[:STOP]
    if Counter(r["dataset"] for r in table) != {"val": 4, "SDP": 4}:
        raise ValueError("Unbalanced VAE sensitivity sample")
    for offset in range(0, STOP, BATCH):
        yield offset, table[offset : offset + BATCH]


def record_path(work, method, first):
    return work / "vae100" / "checks" / method / f"{first:04d}.json.gz"


def source_scores(work, stamp, method, rows):
    r = load(name(work, "test", method, rows[0]["position"]))
    return validate_record(r, method, rows, stamp)


def path_for(work, emitter, first, task):
    return work / "vae100" / "paths" / emitter / f"{first:04d}" / (task + ".npz")


def tracks(path, expected, stamp):
    with np.load(path, allow_pickle=False) as f:
        values = f["traces"]
        if (
            str(f["signature"]) != stamp
            or int(f["iterations"]) != ITERATIONS
            or f["queries"].tolist() != expected
            or list(STEPS) != f["steps"].tolist()
            or values.shape != (len(expected), len(STEPS), 4, 64, 64)
            or values.dtype != np.float32
            or not np.isfinite(values).all()
        ):
            raise ValueError("Unexpected decoder inversion")
        paths = [dict(zip(STEPS, v, strict=True)) for v in values]
        if digests(paths) != f["paths"].tolist():
            raise ValueError("Changed VAE-100 path")
        return paths


def paired_input(work, stamp, method, rows, task, source):
    initial = rows[0]["position"]
    images, prev = read_cache(pixels_path(work, "test", method, initial, task), stamp)
    original = {(v["position"], v["task"]): (v["query"], v["trace"]) for v in source}
    seen = list(zip(pixel_digest(images), digests(prev), strict=True))
    if seen != [original[r["position"], task] for r in rows]:
        raise ValueError("Sensitivity input differs from the corresponding main batch")
    return images


def invert(work, stamp, emitter, backend):
    if emitter not in EMITTERS:
        raise ValueError("One trace per independent issuer is required")
    reader = Inverter(backend)
    start = time.monotonic()
    for first, rows in blocks(emitter):
        reference = source_scores(work, stamp, emitter, rows)
        for task in QUERY:
            images = paired_input(work, stamp, emitter, rows, task, reference)
            path = path_for(work, emitter, first, task)
            ids = pixel_digest(images)
            if not path.exists():
                path.parent.mkdir(exist_ok=True, parents=True)
                paths = []
                for j in range(0, len(images), 2):
                    paths.extend(reader.invert(images[j : j + 2], ITERATIONS))
                save(
                    path,
                    traces=path_array(paths),
                    queries=ids,
                    steps=STEPS,
                    paths=digests(paths),
                    iterations=ITERATIONS,
                    signature=stamp,
                )
            tracks(path, ids, stamp)
            print("vae", emitter, first, task, round(time.monotonic() - start), flush=True)


def reread(work, stamp, method, backend):
    adapter = family(method).Adapter(method, backend)
    configure(adapter, method, work, "test", stamp)
    for first, rows in blocks(method):
        out = record_path(work, method, first)
        source = source_scores(work, stamp, method, rows)
        if not out.exists():
            scores = []
            for task in tasks_for(method, "test"):
                condition = "clean" if task == "wrong_key" else task
                images = paired_input(work, stamp, method, rows, condition, source)
                path = path_for(work, origin(method), first, condition)
                paths = tracks(path, pixel_digest(images), stamp)
                keys = [issuer_key(method, r, wrong=task == "wrong_key") for r in rows]
                positions = [r["position"] for r in rows]
                scores.extend(measure(adapter, images, paths, keys, positions, task))
            save_once(out, make_record(method, rows, scores, stamp, {"vae_steps": ITERATIONS}))
        record = load(out)
        validate_record(record, method, rows, stamp)
        print("reread", method, first, record["digest"], flush=True)


def changed_inputs(a, b):
    if [(identifier(v), v["query"]) for v in a] != [(identifier(v), v["query"]) for v in b]:
        raise ValueError("Unpaired primary and VAE-100 comparisons")


def paired_table(method, point, before, after):
    changed_inputs(before, after)
    signed = population(method, "test")
    for mode in MODES:
        observations = []
        for a, b in zip(before, after, strict=True):
            x = decision(method, a, point[mode])
            y = decision(method, b, point[mode])
            expected = signed[a["position"]]["issue"]
            correct = y == "W" and b["raw"].get("index_hat") == expected
            observations.append((a["task"], x, y, int(correct)))
        for task in (*tasks_for(method, "test"), "edits", "rewrites"):
            rows = [r for r in observations if r[0] in tasks(task)]
            n = STOP * len(tasks(task))
            if len(rows) != n:
                raise ValueError("Missing sensitivity queries")
            labels = Counter(y for _, _, y, _ in rows)
            yield {
                "method": method,
                "mode": mode,
                "route": "rgb" if FAMILY[method] == "semantic" else "vae100",
                "task": task,
                "n": n,
                "before_W": sum(x == "W" for _, x, _, _ in rows),
                "gained_W": sum(x != "W" and y == "W" for _, x, y, _ in rows),
                "lost_W": sum(x == "W" and y != "W" for _, x, y, _ in rows),
                **{f"after_{c}": labels[c] for c in "WFUN"},
                "after_W_correct": (
                    sum(v[3] for v in rows) if can_identify(method) and task != "wrong_key" else None
                ),
            }


def summarize(work, stamp):
    after = {}
    results = []
    records = {}
    for method in FAMILY:
        point = verify(load(work / "points" / f"{method}.json"), method, stamp)
        before, rows_all, files = [], [], []
        for first, rows in blocks(method):
            primary = source_scores(work, stamp, method, rows)
            before.extend(primary)
            if method in TRACE_METHODS:
                raw = load(record_path(work, method, first))
                files.append(raw)
                if raw["runtime"] != {"vae_steps": ITERATIONS}:
                    raise ValueError("Unexpected sensitivity configuration")
                rows_all.extend(validate_record(raw, method, rows, stamp))
            else:
                rows_all.extend(primary)
        after[method] = rows_all
        records[method] = files
        results.extend(paired_table(method, point, before, rows_all))
    for m, base in DERIVED.items():
        compare_shared(after[base], after[m], m)
    folder = work / "reports" / "vae100"
    data = {"signature": stamp, "n": STOP, "iterations": ITERATIONS, "checks": records}
    exact_file(folder / "observations.json.gz", {**data, "digest": digest(data)})
    path = folder / "paired.csv"
    content = encode(results)
    if not path.exists():
        with path.open("xb") as f:
            f.write(content)
    if path.read_bytes() != content:
        raise ValueError("Changed VAE sensitivity results")
    print("verified VAE-100", len(results), digest(data))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("action", choices=("invert", "read", "summarize"))
    p.add_argument("method", nargs="?", choices=TRACE_METHODS)
    args = p.parse_args()
    os.umask(0o077)
    stamp = fingerprint("test")
    require_points(args.work, stamp)
    if args.action == "summarize":
        if args.method is not None:
            p.error("Summarize all available readers together")
        summarize(args.work, stamp)
        return
    if not args.method or args.action == "invert" and args.method not in EMITTERS:
        p.error("Choose an eligible method for this operation")
    reserve()
    require_dino = args.action == "read" and needs_dino(args.method)
    backend = Backend(Assets.from_env(instance_only=not require_dino))
    action = invert if args.action == "invert" else reread
    action(args.work, stamp, args.method, backend)
    print("complete", args.method, args.action, backend.torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
