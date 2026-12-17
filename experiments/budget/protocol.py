"""Locked sampling, operating points, endpoints and budget for a fresh comparison."""

from __future__ import annotations

import argparse
import os
from functools import lru_cache
from pathlib import Path

from experiments.frontier import points
from experiments.frontier.study import require_points
from experiments.frontier.suite import ATTACKS, BENIGN, fingerprint, load, save_once
from experiments.sd21.protocol import digest

from .engine import BASES, fingerprint_files
from .panel import COUNTS, public

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "protocol.json"
CHOICE = ROOT / "choice.json"
CANDIDATE = "pilotbind_lite"
ARMS = (*BASES, CANDIDATE)
EXTERNAL = ("gspp_s", "tripwire_gspp", "seal")
REFERENCE = "a6faf62de80f918e5b511c2b2e47af88efb5df7c38db07eb30dc00d7a8080ac1"
PANEL = "681a684632041a25d680bef570f11e046d3ba42528ac79643f948b9d774811fa"
PRIMARY = "all_safe"
SECONDARY = ("clean", "edits", *ATTACKS)


def plan(thresholds):
    study = fingerprint("test")
    if study != REFERENCE or digest(public()) != PANEL or set(thresholds) != set(BASES):
        raise ValueError("Changed reference experiment or unrecognized panel")
    for m, record in thresholds.items():
        if not points.verify(record, m, study)["within_cap"]:
            raise ValueError("Baseline calibration exceeds the common cap")
    files = [ROOT / name for name in ("panel.py", "protocol.py", "engine.py", "controls.py")]
    files += [
        ROOT.parent / "frontier" / s for s in ("inference.py", "quality.py", "controls.py", "run.py")
    ]
    sources = {f.relative_to(ROOT.parent).as_posix(): fingerprint_files([f])[f.name] for f in files}
    return {
        "frontier": study,
        "panel": PANEL,
        "sources": sources,
        "counts": COUNTS,
        "arms": list(ARMS),
        "reference_points": thresholds,
        "selection": "Choose one Lite variant from development and tuning evidence before opening confirmation scores.",
        "cost": {
            "maximum_issuer_steps": 100,
            "maximum_reader_steps_including_guard": 50,
            "final_draw": "SD 2.1 512x512, DPM solver order one, 50 steps, CFG 7.5",
            "workload": "One issue plus one blind verification. Equal weight per signed query for mean verification time.",
            "measure": "Synchronize CUDA at call boundaries. Batch four, arithmetic mean per image. Also report medians, clean verification, and peak allocation.",
            "omissions": "Exclude weights loading, disk, metric computation and public edits, including the extra 50-step attacker inversion.",
        },
        "attacker": "Published basic Reprompt with empty-prompt 50-step inversion of each released image, same target for both models.",
        "benign": list(BENIGN),
        "rewrites": list(ATTACKS),
        "controls": "1000 independent unmarked references for calibration and 1000 fresh test negatives. No more than five matched calibration passes.",
        "rotation": "20 consecutive sources per key, 25 test keys. Each test key sees 20 real and 20 synthetic negatives. Cycle to next issuer for wrong-key checks.",
        "decisions": "W denotes accepted. Report non-W labels separately, including uncertain or absent signatures. Incorrect IDs on W are audited separately.",
        "primary": {
            "name": PRIMARY,
            "success": "W for clean and all five edits, no W on either rewrite for the same source.",
            "comparators": list(EXTERNAL),
            "policy": "matched",
            "test": "Two-sided exact block sign flip over 25 paired keys. Holm over three primary comparisons at 0.05.",
        },
        "secondary": {
            "metrics": list(SECONDARY),
            "test": "Holm over 12 comparator by endpoint contrasts. Native points, other endpoints, subgroups and old issuers are descriptive.",
            "uncertainty": "50,000 paired key-block bootstrap draws. Report unadjusted source and block P values.",
            "quality": "CLIP ViT-L/14 source alignment and target alignment on rewrites. Use the same unsigned seed for a quality reference.",
        },
    }


def lock(file, data):
    if file.exists():
        if load(file) != data:
            raise ValueError(f"Refusing to replace {file.name}")
    else:
        save_once(file, data)


@lru_cache(maxsize=1)
def protocol():
    registered = load(PROTOCOL)
    if plan(registered["reference_points"]) != registered:
        raise ValueError("Locked protocol changed")
    return registered


def arm(method):
    if method not in ARMS:
        raise ValueError("Unknown confirmation arm")
    if method == CANDIDATE:
        from .select import choice

        release, variant = choice()
        return digest(release), variant
    return digest({"experiment": digest(protocol()), "method": method}), None


def freeze(work):
    reference = work.parent / "frontier"
    require_points(reference, REFERENCE, "large")
    thresholds = {m: points.derive(reference, m, REFERENCE) for m in BASES}
    if any(load(reference / "points" / (m + ".json")) != r for m, r in thresholds.items()):
        raise ValueError("Reference threshold does not reproduce from calibration observations")
    spec = plan(thresholds)
    lock(work / "protocol.json", spec)
    if PROTOCOL.exists() and protocol() != spec:
        raise ValueError("Unexpected protocol")
    return spec


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    spec = freeze(args.work)
    print(
        "complete",
        digest(spec),
        {m: v["null_counts"]["matched"]["pass"] for m, v in spec["reference_points"].items()},
    )


if __name__ == "__main__":
    main()
