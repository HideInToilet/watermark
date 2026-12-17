"""A paired development-only study of whether disagreement merits a third short preview."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import replace
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.frontier.inputs import panel, prompts
from experiments.frontier.suite import BENIGN, QUERY, load, save_once
from experiments.sd21.protocol import digest
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend
from pilotbind.lite.codec import embed
from pilotbind.lite.projection import OrthogonalSketch, parts
from pilotbind.recovery.trellis import SignTrellis
from pilotbind.recovery.verified import READ_WEIGHTS, blend

from . import engine, shaping
from .develop import OPTIONS, stamp
from .diagnose import aggregate
from .panel import public, read
from .protocol import lock

BASE = OPTIONS["three10fast"].recipe
SHORT = replace(BASE, previews=BASE.previews[:2], rates=BASE.rates[:2])
MODES = ("always_two", "always_three", "conditional")
LATIN = (MODES, MODES[1:] + MODES[:1], MODES[2:] + MODES[:2])
ORDER = LATIN + tuple(v[::-1] for v in LATIN)


def agreement(first, second):
    """A cosine for each descriptor. The local term averages the 16 cells."""
    a, b = dict(parts(first)), dict(parts(second))
    return math.fsum(
        w * float(a[k] @ b[k])
        for k, w in zip(("sscd", "dinov2", "local_grid", "phys_lf"), READ_WEIGHTS, strict=True)
    )


def generate(backend, key, labels, ids, seeds, threshold):
    if not labels or not len(labels) == len(ids) == len(seeds) or len(set(ids)) != len(ids):
        raise ValueError("Unpaired issuance")
    if threshold is not None and not -1 <= threshold <= 1:
        raise ValueError("Invalid stability threshold")
    signs = [key.encode_signs(i, r)[0] for i, r in zip(ids, seeds, strict=True)]
    sketches = [OrthogonalSketch(key.k_prng, i) for i in ids]
    z = np.stack([s.draft(b) for s, b in zip(sketches, signs, strict=True)])
    aligned = [None] * len(labels)

    def update(selection, j):
        images = backend.preview(
            [labels[i] for i in selection], z[selection], steps=BASE.previews[j], order=BASE.order
        )
        feats = backend.features(images)
        consistency = []
        for i, new in zip(selection, feats, strict=True):
            if j == 1:
                consistency.append(agreement(aligned[i], new))
            aligned[i] = blend(aligned[i], new, BASE.rates[j])
            z[i] = embed(sketches[i], signs[i], aligned[i], BASE.strength)
        return consistency

    group = list(range(len(ids)))
    update(group, 0)
    consistency = update(group, 1)
    if threshold is None:
        return None, consistency
    extra = [i for i, c in enumerate(consistency) if c < threshold]
    if extra:
        update(extra, 2)
    return backend.generate(labels, z), consistency


def inputs(rows, keys):
    if len(set(keys)) != 1:
        raise ValueError("Crossed key block")
    return (
        [r["text"] for r in rows],
        [r["issue"] for r in rows],
        engine.reference_seeds(keys[0], [r["seed"] for r in rows]),
    )


class Conditional(shaping.MeasuredSystem):
    def __init__(self, backend, threshold):
        super().__init__("conditional", backend, variant("conditional"))
        self.threshold = threshold
        self.stability = None

    def generate(self, rows, keys):
        images, self.stability = generate(
            self.backend, self.reader.key(keys[0]), *inputs(rows, keys), self.threshold
        )
        return images


def variant(mode):
    if mode not in MODES:
        raise ValueError("Unknown conditional timing arm")
    return shaping.Measured(SHORT if mode == "always_two" else BASE, 20)


def signature():
    return digest(
        {
            "module": engine.fingerprint_files([Path(__file__)]),
            "reference": stamp("conditional", variant("conditional")),
            "dev": digest(panel()["dev"]),
            "tune": digest(public()["tune"]),
        }
    )


def calibrate(rows, backend):
    if len(rows) != 32 or any(r["phase"] != "dev" for r in rows):
        raise ValueError("Use 32 development prompts")
    results = []
    for i in range(0, len(rows), 4):
        block = rows[i : i + 4]
        keys = [engine.master("conditional", r) for r in block]
        _, v = generate(backend, SignTrellis(keys[0]), *inputs(block, keys), None)
        results.extend(v)
    return {"signature": signature(), "stability": results, "threshold": median(results)}


def verify(data, mode, rows, tag):
    engine.validate(data, mode, variant(mode), rows, tag)
    obs = data["stability"]
    if mode == "conditional":
        if len(obs) != len(rows) or not all(-1.000001 <= v <= 1.000001 for v in obs):
            raise ValueError("Missing conditional choices")
    elif obs is not None:
        raise ValueError("Unexpected choices for a fixed schedule")
    return data


def run(work, wait):
    folder = work / "conditional"
    rows = read(work, "tune")
    engine.ready(wait)
    b = LiteBackend(Assets.from_env(transfer=True))
    trigger = folder / "trigger.json"
    if not trigger.exists():
        lock(trigger, calibrate(prompts(work.parent / "frontier", "dev"), b))
    record = load(trigger)
    threshold = record["threshold"]
    if record["signature"] != signature() or threshold != median(record["stability"]):
        raise ValueError("The conditional rule changed")
    print("stability threshold", threshold, flush=True)
    # Warm the preview and all descriptor paths equally after a restart.
    sample = prompts(work.parent / "frontier", "dev")[:4]
    warm = Conditional(b, threshold)
    warm.generate(sample, [engine.master("conditional", r) for r in sample])
    systems = {
        m: Conditional(b, threshold) if m == "conditional" else shaping.MeasuredSystem(m, b, variant(m))
        for m in MODES
    }
    tag = digest(record)
    for i in range(0, 80, 4):
        block = rows[i : i + 4]
        for mode in ORDER[(i // 4) % len(ORDER)]:
            path = engine.score_file(folder, mode, i)
            s = systems[mode]
            if not path.exists():
                scores, time = engine.signed_batch(s, block, None, retain=False)
                data = engine.record(mode, s.variant, block, tag, scores, time)
                data.pop("digest")
                data["stability"] = getattr(s, "stability", None)
                data["digest"] = digest(data)
                save_once(path, verify(data, mode, block, tag))
            verify(load(path), mode, block, tag)
        print("development", i + 4, "of 80", flush=True)


def by_stability(batches, mode, choices):
    noted = {
        (s["position"], s["task"]): shaping.verdict(s["raw"], variant(mode))[0] == "W"
        for b in batches
        for s in b["scores"]
    }
    correct = [all(noted[i, t] == (t in BENIGN) for t in QUERY) for i in range(len(choices))]
    if len(noted) != len(choices) * len(engine.CONDITIONS):
        raise ValueError("Missing conditional results")
    return {
        "stable": sum(v and not more for v, more in zip(correct, choices, strict=True)),
        "unstable": sum(v and more for v, more in zip(correct, choices, strict=True)),
    }


def report(work):
    folder = work / "conditional"
    rule = load(folder / "trigger.json")
    if (
        rule["signature"] != signature()
        or len(rule["stability"]) != 32
        or rule["threshold"] != median(rule["stability"])
    ):
        raise ValueError("Wrong trigger")
    rows = public()["tune"]
    result = {"threshold": rule["threshold"], "signature": digest(rule), "methods": {}}
    groups = {}
    cards = set()
    for m in MODES:
        batches = [
            verify(load(engine.score_file(folder, m, i)), m, rows[i : i + 4], digest(rule))
            for i in range(0, 80, 4)
        ]
        cards.update(d["device"]["gpu"] for d in batches)
        groups[m] = batches
        summary = aggregate(m, variant(m), rows, batches)
        result["methods"][m] = {
            **{
                k: summary[k] for k in ("n", "all_safe", "edits", "pass", "wrong_id", "issue", "verify")
            },
            "mean_issue": mean(x["runtime"]["clean"]["render"] / 4 for x in batches),
            "mean_verify": mean(x["runtime"][t]["verify"] / 4 for x in batches for t in QUERY),
            "evidence": digest([x["digest"] for x in batches]),
        }
    if len(cards) != 1:
        raise ValueError("Expected one GPU")
    choices = [c < rule["threshold"] for g in groups["conditional"] for c in g["stability"]]
    for mode, batch in groups.items():
        detail = by_stability(batch, mode, choices)
        if sum(detail.values()) != result["methods"][mode]["all_safe"]:
            raise ValueError("Conditional strata differ from main counts")
        result["methods"][mode]["joint_by_stability"] = detail
    result["extra_previews"] = sum(choices)
    result["mean_guided_steps"] = SHORT.steps + BASE.previews[-1] * mean(choices)
    pixels = {
        m: [r["query"] for g in batch for r in g["scores"] if r["task"] == "clean"]
        for m, batch in groups.items()
    }
    result["identical_fixed_images"] = sum(
        pixels["conditional"][i] == pixels["always_three" if more else "always_two"][i]
        for i, more in enumerate(choices)
    )
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("--wait", type=int, default=0)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    out = args.work / "conditional/summary.json"
    if not args.verify:
        run(args.work, args.wait)
        lock(out, report(args.work))
    if report(args.work) != load(out):
        raise ValueError("Changed conditional estimates")
    print("verified", load(out))


if __name__ == "__main__":
    main()
