"""Compare read budgets on the same cached images from the development split."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from experiments.frontier.controls import pixel_digest
from experiments.frontier.inputs import panel
from experiments.frontier.run import digests, read_cache
from experiments.frontier.suite import QUERY, load, save_once
from experiments.sd21.protocol import digest
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend

from .calibrated import system_for
from .develop import BASE_OPTIONS, OPTIONS, READER_STEPS, shortened, stamp
from .engine import master, observations, pixels, ready, record, score_file, timed, validate


def rescore(system, rows, reference, folder):
    backend = system.backend
    method = system.method
    reads = []
    runtime = {}
    keys = [master(method, v) for v in rows]
    wrong = [master(method, v, True) for v in rows]
    old = {(s["position"], s["task"]): (s["query"], s["trace"]) for s in reference["scores"]}
    for task in QUERY:
        images, saved = read_cache(folder / (task + ".npz"), reference["stamp"])
        if list(zip(pixel_digest(images), digests(saved), strict=True)) != [
            old[r["position"], task] for r in rows
        ]:
            raise ValueError("Changed development image")
        backend.torch.cuda.reset_peak_memory_stats()
        (paths, raw), elapsed = timed(backend, system.read, images, keys)
        reads.extend(observations(rows, task, images, paths, raw))
        runtime[task] = {
            **reference["runtime"][task],
            "verify": elapsed,
            "peak": backend.torch.cuda.max_memory_allocated(),
        }
        if task == "clean":
            clean = images, paths
    raw, elapsed = timed(backend, system.reader.score, *clean, wrong)
    runtime["wrong_key"] = {"read": elapsed}
    reads += observations(rows, "wrong_key", *clean, raw)
    return reads, runtime


def evaluate(directory, backend, base, steps, rows):
    method = shortened(base, steps)
    original = OPTIONS[base]
    if steps == original.steps:
        raise ValueError("A replay requires a different inversion length")
    variant = OPTIONS[method]
    if original.recipe != variant.recipe:
        raise ValueError("Cannot change the issuer in a read-only comparison")
    source_stamp = stamp(base, original)
    target_stamp = stamp(method, variant)
    system = system_for(method, backend, variant)
    for start in range(0, len(rows), 4):
        group = rows[start : start + 4]
        first = group[0]["position"]
        reference = validate(
            load(score_file(directory, base, first)), base, original, group, source_stamp
        )
        file = score_file(directory, method, first)
        if not file.exists():
            scores, times = rescore(
                system, group, reference, pixels(directory, base, first, source_stamp)
            )
            data = record(method, variant, group, target_stamp, scores, times)
            # Preserve the original time of issuance and identify the device used for the new reader.
            data["reused_render"] = reference["digest"]
            data["digest"] = digest({k: v for k, v in data.items() if k != "digest"})
            validate(data, method, variant, group, target_stamp)
            save_once(file, data)
        data = validate(load(file), method, variant, group, target_stamp)
        if data.get("reused_render") != reference["digest"] or [s["query"] for s in data["scores"]] != [
            s["query"] for s in reference["scores"]
        ]:
            raise ValueError("Inconsistent replay record")
        print("read", method, first, round(sum(data["runtime"][t]["verify"] for t in QUERY) / 32, 3))
    print("complete", method, len(rows))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("methods", nargs="+", choices=BASE_OPTIONS)
    cli.add_argument("--steps", type=int, nargs="+", choices=READER_STEPS, required=True)
    cli.add_argument("--wait", type=int, default=0)
    args = cli.parse_args()
    os.umask(0o077)
    directory = args.work / "dev"
    rows = panel()["dev"]
    for m in args.methods:
        for first in range(0, len(rows), 4):
            file = score_file(directory, m, first)
            if not file.is_file():
                raise FileNotFoundError(file)
    ready(args.wait)
    backend = LiteBackend(Assets.from_env())
    for n in args.steps:
        for m in args.methods:
            evaluate(directory, backend, m, n, rows)


if __name__ == "__main__":
    main()
