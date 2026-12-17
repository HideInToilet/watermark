"""Paired CLIP alignment on the actual images passed to the verifiers."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from experiments.frontier.controls import pixel_digest
from experiments.frontier.quality import CONDITIONS, Clip, alignment, verify
from experiments.frontier.run import digests, read_cache
from experiments.frontier.suite import load, save_once
from experiments.sd21.protocol import digest

from .controls import unsigned
from .engine import pixels, ready, score_file, validate
from .panel import read
from .preview import CONTROL, definition
from .protocol import ARMS, arm, protocol
from .study import window

METHODS = (*ARMS, "unsigned")


def signature(method):
    if method == CONTROL:
        return definition()
    if method == "unsigned":
        return digest({"experiment": digest(protocol()), "method": method}), None
    return arm(method)


def measure(clip, work, method, rows, stamp, variant, source, target):
    first = rows[0]["position"]
    if method != "unsigned":
        signed = load(score_file(work / "test", method, first))
        obs = validate(signed, method, variant, rows, stamp)["scores"]
        expected = {(r["position"], r["task"]): (r["query"], r["trace"]) for r in obs}
    scores = []
    for t in ("clean",) if method == "unsigned" else CONDITIONS:
        if method == "unsigned":
            images, _ = unsigned(None, work, rows, reference=True)
        else:
            cache = pixels(work / "test", method, first, stamp)
            images, paths = read_cache(cache / (t + ".npz"), stamp)
            hashes = list(zip(pixel_digest(images), digests(paths), strict=True))
            if hashes != [expected[r["position"], t] for r in rows]:
                raise ValueError("CLIP and the verifier received different inputs")
        features = clip.embed(images=images)
        if t == "clean":
            clean = features
        data = alignment(features, source, target, clean)
        for row, pix, values in zip(rows, pixel_digest(images), data, strict=True):
            scores.append(
                {"method": method, "task": t, "position": row["position"], "query": pix, **values}
            )
    record = {"signature": stamp, "first": first, "phase": "test", "method": method, "points": scores}
    return {**record, "digest": digest(record)}


def file(work, method, first):
    return work / "quality" / method / f"{first:04d}.json.gz"


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("methods", nargs="+", choices=(*METHODS, CONTROL))
    cli.add_argument("--first", type=int, default=0)
    cli.add_argument("--stop", type=int)
    cli.add_argument("--wait", type=int, default=0)
    args = cli.parse_args()
    os.umask(0o077)
    table = window(read(args.work, "test"), args.first, args.stop)
    methods = {m: signature(m) for m in args.methods}
    for m in methods:
        for r in table[::4]:
            first = r["position"]
            required = (
                args.work / "cache" / "unsigned" / f"{first:04d}.npz"
                if m == "unsigned"
                else score_file(args.work / "test", m, first)
            )
            if not required.is_file():
                raise FileNotFoundError(required)
    ready(args.wait)
    clip = Clip()
    for j in range(0, len(table), 4):
        rows = table[j : j + 4]
        src = clip.embed(text=[r["text"] for r in rows])
        target = clip.embed(text=[r["target"] for r in rows])
        for m, (stamp, variant) in methods.items():
            f = file(args.work, m, rows[0]["position"])
            if not f.exists():
                scores = measure(clip, args.work, m, rows, stamp, variant, src, target)
                verify(scores, rows, m, stamp)
                save_once(f, scores)
            verify(load(f), rows, m, stamp)
        if j == 0 or (j + 4) % 20 == 0:
            print("alignment", rows[-1]["position"] + 1, len(methods))
    print("complete", list(methods), len(table))


if __name__ == "__main__":
    main()
