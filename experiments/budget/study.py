"""Finite, restartable comparisons. One issuer per process on one idle device."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from experiments.frontier.inputs import prompts
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend

from .calibrated import system_for
from .controls import prepare, score_controls
from .engine import execute, ready
from .panel import read
from .protocol import ARMS, CANDIDATE, arm, protocol

SPLITS = {
    "negative_bank": "negative",
    "reference": "test",
    "calibration": "null_cal",
    "negative": "negative",
    "signed": "test",
}


def window(table, first, stop):
    end = len(table) if stop is None else stop
    if not 0 <= first < end <= len(table) or first % 20 or end % 20:
        raise ValueError("Expected a range of complete 20-source blocks")
    return table[first:end]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("stage", choices=SPLITS)
    cli.add_argument("method", choices=ARMS, nargs="?")
    cli.add_argument("--first", type=int, default=0)
    cli.add_argument("--stop", type=int)
    cli.add_argument("--wait", type=int, default=0)
    args = cli.parse_args()
    os.umask(0o077)
    bank = args.stage in ("negative_bank", "reference")
    if bank != (args.method is None):
        cli.error("Only bank creation runs without a verifier")
    if args.stage == "calibration" and args.method != CANDIDATE:
        cli.error("The frozen reference study supplies baseline calibration")
    protocol()
    part = SPLITS[args.stage]
    if part == "null_cal":
        table = prompts(args.work.parent / "frontier", part)
    else:
        table = read(args.work, part)
    rows = window(table, args.first, args.stop)
    if not bank:
        stamp, variant = arm(args.method)
        if args.stage == "negative":
            for row in rows[::4]:
                file = args.work / "cache" / "negative" / f"{row['position']:04d}.npz"
                if not file.is_file():
                    raise FileNotFoundError(file)
        if args.method == CANDIDATE and args.stage != "calibration":
            from .select import calibration

            if not calibration(args.work)["within_cap"]:
                raise ValueError("Lite calibration exceeds the prespecified maximum")
    ready(args.wait)
    backend = LiteBackend(
        Assets.from_env(transfer=args.stage == "signed", instance_only=bank or args.method == "seal")
    )
    if bank:
        prepare(backend, args.work, rows, args.stage == "reference")
    else:
        system = system_for(args.method, backend, variant)
        if args.stage == "signed":
            execute(system, rows, args.work / "test", stamp)
        else:
            score_controls(system, args.work, rows, stamp, calibration=args.stage == "calibration")
    print("finished", args.stage, args.method, len(rows))


if __name__ == "__main__":
    main()
