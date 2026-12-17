"""Execute a bounded portion of the paired study on a selected idle GPU."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

from experiments.sd21.idle import reserve
from experiments.sd21.protocol import digest
from pilotbind.images import Assets, Backend

from .expanded import TOTAL, expanded_prompts
from .inputs import prompts
from .points import freeze, verify
from .run import execute
from .suite import FAMILY, GS_FOCUS, LARGE, fingerprint, load, needs_dino, save_once, size

POSITIVE_CAL = {"prc", "gspp", *(m for m in FAMILY if FAMILY[m] in {"geometry", "semantic"})}


GROUPS = {"gspp": GS_FOCUS, "large": LARGE, "full": tuple(FAMILY)}
CATALOGS = {"gspp": "calibrated_gspp.json", "large": "calibrated_large.json", "full": "calibrated.json"}


def group_for(methods):
    for group, members in GROUPS.items():
        if methods and set(methods) <= set(members):
            return group
    raise ValueError("Unknown study group")


def catalog(work, signature, group="full"):
    points = {}
    for method in sorted(GROUPS[group]):
        path = work / "points" / (method + ".json")
        spec = verify(load(path), method, signature)
        points[method] = spec["digest"]
    return {"signature": signature, "points": points}


def finalize_points(work, signature, group="full"):
    """Rebuild working points without reading any test measurements."""
    for method in sorted(GROUPS[group]):
        freeze(work, method, signature)
    path = work / CATALOGS[group]
    summary = catalog(work, signature, group)
    if group != "gspp":
        require_points(work, signature, "gspp" if group == "large" else "large")
    if path.exists():
        if load(path) != summary:
            raise ValueError("Changed calibration digest")
    else:
        save_once(path, summary)
    return digest(summary)


def require_points(work, signature, group="full"):
    if catalog(work, signature, group) != load(work / CATALOGS[group]):
        raise ValueError("All applicable working points must be fixed before confirmation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "stage",
        choices=(
            "score_gspp_controls",
            "calibrate",
            "finalize_gspp",
            "finalize_large",
            "finalize",
            "evaluate",
            "test",
            "null_test",
        ),
    )
    parser.add_argument("methods", nargs="*")
    parser.add_argument("--first", type=int, default=0, help="Test source at the first key boundary")
    parser.add_argument("--stop", type=int, help="Exclusive test key boundary")
    args = parser.parse_args()
    os.umask(0o077)
    signature = fingerprint("null_cal")
    if args.stage == "score_gspp_controls":
        if args.methods or args.first != 0 or args.stop is not None:
            parser.error("The full frozen GS++ calibration panel is required")
        controls = prompts(args.work, "null_cal")
        for method in ("gspp", "gcos_gspp", "lspd_gspp"):
            execute(None, args.work, controls, method, signature)
            if method == "gspp":
                point = freeze(args.work, method, signature)
                print("frozen GS++ carrier", point["digest"], point["within_cap"], flush=True)
        return
    if args.stage.startswith("finalize"):
        if args.methods:
            parser.error("Finalize the complete set of operating points")
        print(
            "calibration",
            finalize_points(args.work, signature, args.stage.partition("_")[2] or "full"),
        )
        return
    if (
        not args.methods
        or set(args.methods) - FAMILY.keys()
        or len(set(args.methods)) != len(args.methods)
    ):
        parser.error("Specify one or more distinct study methods")
    upper = min(size(m) for m in args.methods)
    stop = upper if args.stop is None else args.stop
    if not 0 <= args.first < stop <= upper or args.first % 20 or stop % 20:
        parser.error("Use complete test key blocks")
    restricted = args.first != 0 or args.stop is not None
    if restricted and args.stage != "test":
        parser.error("Slicing is only available for the test stage")
    phases = {
        "calibrate": ("cal", "null_cal"),
        "evaluate": ("null_test", "test"),
        "test": ("test",),
        "null_test": ("null_test",),
    }[args.stage]
    if args.stage != "calibrate":
        require_points(args.work, signature, group_for(args.methods))
    use_dino = any(needs_dino(m) for m in args.methods)
    if use_dino and any(FAMILY[m] == "seal" for m in args.methods):
        parser.error("Run the captioner separately on 24 GiB devices")
    rows = {p: prompts(args.work, p) for p in phases if p != "test"}
    if "test" in phases:
        rows["test"] = expanded_prompts(args.work)
        if len(rows["test"]) != TOTAL:
            raise ValueError("Missing signed-panel extension")
    reserve()
    backend = Backend(Assets.from_env(transfer="test" in phases, instance_only=not use_dino))
    for method in args.methods:
        for phase in phases:
            if phase == "cal" and method not in POSITIVE_CAL:
                continue
            print("start", method, phase, signature)
            batch_rows = rows[phase]
            if phase == "test":
                batch_rows = batch_rows[args.first : args.stop or size(method)]
            execute(backend, args.work, batch_rows, method, signature)
            gc.collect()
            backend.torch.cuda.empty_cache()
        if args.stage == "calibrate":
            spec = freeze(args.work, method, signature)
            print("calibrated", method, spec["digest"], spec["within_cap"])
    print("study segment complete", args.stage, args.methods)


if __name__ == "__main__":
    main()
