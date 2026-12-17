"""Control the cost of short previews while holding the reader and final draw fixed."""

from __future__ import annotations

import argparse
import gc
import os
from dataclasses import asdict, replace
from pathlib import Path

from experiments.frontier.suite import load
from experiments.sd21.protocol import digest
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend

from . import engine, lanes
from .calibrated import Calibrated, system_for
from .develop import stamp
from .panel import read
from .protocol import CANDIDATE, EXTERNAL, arm, lock, protocol
from .select import calibration
from .study import window

CONTROL = "pilotbind_preview20"
# The order and number of updates are fixed. Only the count of solver steps changes.
SCHEDULES = {
    (24,): (20,),
    (4, 6): (8, 12),
    (6, 8): (8, 12),
    (8, 8, 12): (6, 6, 8),
}


def adjust(original):
    if not isinstance(original, Calibrated) or original.steps != 20 or original.guard:
        raise ValueError("Expected a fixed blind reader")
    before = original.recipe.previews
    if before not in SCHEDULES:
        raise ValueError("Preview length outside the declared tuning shortlist")
    after = SCHEDULES[before]
    if (
        len(before) != len(after)
        or sum(after) != 20
        or sum(before) > 28
        or max(before + after) > 24
        or min(before + after) < 4
    ):
        raise ValueError("Invalid short-preview control")
    other = replace(original, recipe=replace(original.recipe, previews=after))
    require_common_reader(original, other)
    return other


def require_common_reader(original, other):
    restored = replace(other, recipe=replace(other.recipe, previews=original.recipe.previews))
    if original != restored or original == other or type(original) is not type(other):
        raise ValueError("Only the preview step counts may change")


def definition():
    release, original = arm(CANDIDATE)
    other = adjust(original)
    record = {
        "method": CONTROL,
        "primary": release,
        "protocol": digest(protocol()),
        "program": stamp(CONTROL, other),
        "variant": asdict(other),
        "common_controls": CANDIDATE,
        "analysis": "descriptive",
    }
    return digest(record), other


def verify_group(work, method, rows, device, *, complete):
    tag, variant = arm(CANDIDATE) if method == CANDIDATE else definition()
    done = []
    for i in range(0, len(rows), 4):
        group = rows[i : i + 4]
        path = engine.score_file(work / "test", method, group[0]["position"])
        if not complete and not path.exists():
            continue
        v = engine.validate(load(path), method, variant, group, tag)
        if v["device"]["gpu"] != device or "reused_render" in v:
            raise ValueError("Short-preview comparison requires a separate draw on the assigned card")
        done.append(v["digest"])
    return done


def run(work, lane, wait):
    import fcntl

    directory = work / "lanes"
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if lane not in range(len(lanes.RANGES)) or not device.startswith("GPU-") or "," in device:
        raise ValueError("Specify the single assigned GPU and lane")
    first, stop = lanes.RANGES[lane]
    settings = {"range": [first, stop], "gpu": device, "protocol": digest(protocol())}
    if load(directory / f"lane{lane}.json") != settings:
        raise ValueError("Changing the physical device is not allowed")
    rows = window(read(work, "test"), first, stop)
    if not calibration(work)["within_cap"]:
        raise ValueError("The reader did not pass the independent calibration gate")
    tag, alternative = definition()
    with (directory / f"preview{lane}.lock").open("ab") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        engine.ready(wait)
        import torch

        for m in EXTERNAL:
            if lanes.completed(work, m, rows, False, device) != len(rows):
                raise ValueError("The primary external comparison is incomplete")
        for method, signature, variant in (
            (CANDIDATE, *arm(CANDIDATE)),
            (CONTROL, tag, alternative),
        ):
            existing = verify_group(work, method, rows, device, complete=False)
            print("verified existing", method, len(existing) * 4, "of", len(rows), flush=True)
            if len(existing) * 4 < len(rows):
                before = torch.cuda.memory_allocated()
                b = LiteBackend(Assets.from_env(transfer=True))
                system = system_for(method, b, variant)
                engine.execute(system, rows, work / "test", signature)
                torch.cuda.synchronize()
                del system, b
                gc.collect()
                torch.cuda.empty_cache()
                if torch.cuda.memory_allocated() > before + 64 * 1024**2:
                    raise RuntimeError("Unexpected remaining GPU allocation")
            ids = verify_group(work, method, rows, device, complete=True)
            receipt = {**settings, "method": method, "signature": signature, "batches": digest(ids)}
            lock(directory / f"{method}-{lane}.json", receipt)
            print("completed", method, lane, digest(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("lane", type=int, choices=range(len(lanes.RANGES)))
    parser.add_argument("--wait", type=int, default=0)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.work, args.lane, args.wait)


if __name__ == "__main__":
    main()
