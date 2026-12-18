"""Score a list of independent unmarked controls on one idle evaluation device."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

from . import engine, lanes, panel
from .protocol import CANDIDATE, EXTERNAL, arm, lock
from .select import calibration

METHODS = (*EXTERNAL, CANDIDATE)


def run(work, methods, wait):
    if not methods or not set(methods) <= set(METHODS) or len(set(methods)) != len(methods):
        raise ValueError("Request distinct primary methods")
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not device.startswith("GPU-") or "," in device or os.environ.get("PILOTBIND_REMOTE") != "1":
        raise RuntimeError("Select one authorized measurement device")
    if CANDIDATE in methods and not calibration(work)["within_cap"]:
        raise ValueError("Unmet calibration criterion")
    rows = panel.read(work, "negative")
    if len(rows) != 1000:
        raise ValueError("Missing confirmation controls")
    for i in range(0, len(rows), 4):
        f = work / "cache" / "negative" / f"{i:04d}.npz"
        if not f.is_file():
            raise FileNotFoundError(f)
    todo = [m for m in methods if lanes.completed(work, m, rows, True, device) < len(rows)]
    if todo:
        engine.ready(wait)
        import torch

        for m in todo:
            before = torch.cuda.memory_allocated()
            lanes.run_method(work, m, rows, True)
            gc.collect()
            torch.cuda.empty_cache()
            if torch.cuda.memory_allocated() > before + 64 * 1024**2:
                raise RuntimeError("Unexpected memory use after control run")
    for m in methods:
        if lanes.completed(work, m, rows, True, device) != len(rows):
            raise ValueError("Missing control record")
        receipt = {"method": m, "stamp": arm(m)[0], "gpu": device, "n": len(rows)}
        lock(work / "negative" / f"{m}.json", receipt)
        print("completed controls", receipt, flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("methods", nargs="+", choices=METHODS)
    cli.add_argument("--wait", type=int, default=0)
    args = cli.parse_args()
    os.umask(0o077)
    run(args.work, args.methods, args.wait)


if __name__ == "__main__":
    main()
