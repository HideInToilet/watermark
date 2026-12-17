"""Finite, device-matched confirmation segments for three separate idle GPUs."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

from experiments.frontier.suite import load
from experiments.sd21.protocol import digest
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend

from .calibrated import system_for
from .controls import score_controls
from .engine import BASES, execute, ready, score_file, validate
from .panel import read
from .protocol import ARMS, CANDIDATE, EXTERNAL, arm, lock, protocol
from .study import window

# Every method uses the same GPU on a given source. The final segment has seven keys.
RANGES = ((0, 180), (180, 360), (360, 500))
ORDERS = (
    ("tripwire_gspp", "pilotbind", "seal", "gspp_s", "pilotbind_2p"),
    ("gspp_s", "pilotbind_2p", "tripwire_gspp", "seal", "pilotbind"),
    ("pilotbind", "seal", "gspp_s", "pilotbind_2p", "tripwire_gspp"),
)


def segment(part, lane):
    if lane not in range(len(RANGES)):
        raise ValueError("Unknown GPU segment")
    order = ORDERS[lane]
    if len(order) != len(BASES) or set(order) != set(BASES):
        raise ValueError("Incomplete baseline set")
    if part in ("external", "prior"):
        return tuple(m for m in order if (m in EXTERNAL) == (part == "external"))
    if part == "early":
        return order[:2]
    if part == "late":
        return order[2:]
    if part == "lite":
        return (CANDIDATE,)
    if part == "controls":
        return ARMS[lane :: len(RANGES)]
    raise ValueError("Unknown segment")


def completed(work, method, rows, control, device):
    """Check restart data by digest and batch coverage, without opening aggregate scores."""
    folder = work / ("negative" if control else "test")
    stamp, variant = arm(method)
    done = 0
    for i in range(0, len(rows), 4):
        block = rows[i : i + 4]
        path = score_file(folder, method, block[0]["position"])
        if path.exists():
            record = validate(load(path), method, variant, block, stamp, null=control)
            if record["device"]["gpu"] != device or "reused_render" in record:
                raise ValueError("Device mismatch or repeated rendering")
            done += len(block)
    return done


def run_method(work, method, rows, control):
    stamp, variant = arm(method)
    b = LiteBackend(Assets.from_env(transfer=not control, instance_only=method == "seal"))
    system = system_for(method, b, variant)
    if control:
        score_controls(system, work, rows, stamp, calibration=False)
    else:
        execute(system, rows, work / "test", stamp)
    b.torch.cuda.synchronize()


def run(work, lane, part, wait):
    import fcntl

    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not device.startswith("GPU-") or "," in device or os.environ.get("PILOTBIND_REMOTE") != "1":
        raise RuntimeError("Select a single authorized GPU")
    methods = segment(part, lane)
    control = part == "controls"
    rows = read(work, "negative") if control else window(read(work, "test"), *RANGES[lane])
    directory = work / "lanes"
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / f"lane{lane}.lock").open("ab") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock(
            directory / f"lane{lane}.json",
            {"range": list(RANGES[lane]), "gpu": device, "protocol": digest(protocol())},
        )
        if CANDIDATE in methods:
            from .select import calibration

            if not calibration(work)["within_cap"]:
                raise ValueError("Lite calibration exceeds the prespecified maximum")
        pending = []
        for m in methods:
            n = completed(work, m, rows, control, device)
            print("verified existing", m, n, "of", len(rows), flush=True)
            if n < len(rows):
                pending.append(m)
        if pending:
            ready(wait)
            import torch

            for m in pending:
                if completed(work, m, rows, control, device) == len(rows):
                    continue
                start = torch.cuda.memory_allocated()
                run_method(work, m, rows, control)
                gc.collect()
                torch.cuda.empty_cache()
                if torch.cuda.memory_allocated() > start + 64 * 1024**2:
                    raise RuntimeError("Unexpected GPU allocations after method completion")
                if completed(work, m, rows, control, device) != len(rows):
                    raise ValueError("Incomplete segment")
        receipt = {
            "part": part,
            "lane": lane,
            "gpu": device,
            "first": rows[0]["position"],
            "n": len(rows),
            "methods": {m: arm(m)[0] for m in methods},
        }
        lock(directory / f"{part}-{lane}.json", receipt)
        print("completed", receipt, flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("part", choices=("early", "late", "external", "prior", "lite", "controls"))
    cli.add_argument("lane", type=int, choices=range(len(RANGES)))
    cli.add_argument("--wait", type=int, default=0)
    args = cli.parse_args()
    os.umask(0o077)
    run(args.work, args.lane, args.part, args.wait)


if __name__ == "__main__":
    main()
