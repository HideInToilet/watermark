"""Execute a bounded portion of the paired study on a selected idle GPU."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

from experiments.sd21.idle import reserve
from experiments.sd21.protocol import digest
from pilotbind.images import Assets, Backend

from .inputs import prompts
from .points import freeze, verify
from .run import execute
from .suite import FAMILY, fingerprint, load, needs_dino, save_once

POSITIVE_CAL = {"prc", "gspp", *(m for m in FAMILY if FAMILY[m] in {"geometry", "semantic"})}


def catalog(work, signature):
    points = {}
    for method in sorted(FAMILY):
        path = work / "points" / (method + ".json")
        spec = verify(load(path), method, signature)
        points[method] = spec["digest"]
    return {"signature": signature, "points": points}


def finalize_points(work, signature):
    """Rebuild all working points solely from their authorized calibration records."""
    for method in sorted(FAMILY):
        freeze(work, method, signature)
    path = work / "calibrated.json"
    summary = catalog(work, signature)
    if path.exists():
        if load(path) != summary:
            raise ValueError("Changed calibration digest")
    else:
        save_once(path, summary)
    return digest(summary)


def require_points(work, signature):
    if catalog(work, signature) != load(work / "calibrated.json"):
        raise ValueError("All working points must be fixed before confirmation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("stage", choices=("calibrate", "finalize", "evaluate", "test", "null_test"))
    parser.add_argument("methods", nargs="*")
    parser.add_argument("--first", type=int, default=0, help="Test source at the first key boundary")
    parser.add_argument("--stop", type=int, default=200, help="Exclusive test key boundary")
    args = parser.parse_args()
    os.umask(0o077)
    signature = fingerprint("null_cal")
    if args.stage == "finalize":
        if args.methods:
            parser.error("Finalize the complete set of operating points")
        print("calibration", finalize_points(args.work, signature))
        return
    if (
        not args.methods
        or set(args.methods) - FAMILY.keys()
        or len(set(args.methods)) != len(args.methods)
    ):
        parser.error("Specify one or more distinct study methods")
    if not 0 <= args.first < args.stop <= 200 or args.first % 20 or args.stop % 20:
        parser.error("Use complete test key blocks")
    restricted = args.first != 0 or args.stop != 200
    if restricted and args.stage != "test":
        parser.error("Slicing is only available for the test stage")
    phases = {
        "calibrate": ("cal", "null_cal"),
        "evaluate": ("null_test", "test"),
        "test": ("test",),
        "null_test": ("null_test",),
    }[args.stage]
    if args.stage != "calibrate":
        require_points(args.work, signature)
    use_dino = any(needs_dino(m) for m in args.methods)
    if use_dino and any(FAMILY[m] == "seal" for m in args.methods):
        parser.error("Run the captioner separately on 24 GiB devices")
    rows = {p: prompts(args.work, p) for p in phases}
    if restricted:
        rows["test"] = rows["test"][args.first : args.stop]
    reserve()
    backend = Backend(Assets.from_env(transfer="test" in phases, instance_only=not use_dino))
    for method in args.methods:
        for phase in phases:
            if phase == "cal" and method not in POSITIVE_CAL:
                continue
            print("start", method, phase, signature)
            execute(backend, args.work, rows[phase], method, signature)
            gc.collect()
            backend.torch.cuda.empty_cache()
        if args.stage == "calibrate":
            spec = freeze(args.work, method, signature)
            print("calibrated", method, spec["digest"], spec["within_cap"])
    print("study segment complete", args.stage, args.methods)


if __name__ == "__main__":
    main()
