"""Restricted development runs for the low-cost issuer."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict, replace
from pathlib import Path

from experiments.frontier.inputs import prompts
from experiments.frontier.suite import fingerprint
from experiments.sd21.protocol import digest
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend
from pilotbind.lite.codec import Recipe

from . import calibrated, shaping
from .engine import BASES, Variant, execute, fingerprint_files, ready

OPTIONS = {
    "one28": Variant(Recipe((28,), (1.0,), 1.0), 32),
    "one28b": Variant(Recipe((28,), (1.0,), 0.70), 32),
    "two16": Variant(Recipe((16, 16), (1.0, 0.85), 1.0), 32),
    "two16b": Variant(Recipe((16, 16), (1.0, 0.85), 0.70), 32),
    "three10": Variant(Recipe((10, 10, 12), (1.0, 0.85, 0.70), 0.85), 32),
    "two16o2": Variant(Recipe((16, 16), (1.0, 0.85), 0.85, 2), 32),
    "one40": Variant(Recipe((40,), (1.0,), 0.80), 32),
    "two18": Variant(Recipe((18, 18), (1.0, 0.8), 0.8), 32),
    # Keep the 50-step release and measure verification without a separate purification pass.
    "one24fast": Variant(Recipe((24,), (1.0,), 0.85, 2), 20, False),
    "two13fast": Variant(Recipe((12, 14), (1.0, 0.85), 0.95, 2), 20, False),
    "three8fast": Variant(Recipe((8, 8, 12), (1.0, 0.85, 0.7), 1.0, 2), 20, False),
    "three10fast": Variant(Recipe((8, 10, 14), (1.0, 0.85, 0.7), 1.0), 20, False),
    "four7fast": Variant(Recipe((6, 7, 8, 10), (1.0, 1.0, 0.7, 0.7), 1.0, 2), 20, False),
}


def shortened(name, steps):
    return f"{name}_d{steps}"


OPTIONS.update(shaping.OPTIONS)
OPTIONS.update(
    {
        "solo10": shaping.Measured(Recipe((10,), (1.0,), 0.85, 2), 20),
        "pair10": shaping.Measured(Recipe((4, 6), (1.0, 0.85), 0.85, 2), 20),
        "weak10": shaping.Measured(Recipe((4, 6), (1.0, 0.85), 0.65, 2), 20),
    }
)
OPTIONS.update({"response_" + name: calibrated.calibrated(v) for name, v in OPTIONS.items()})
BASE_OPTIONS = tuple(OPTIONS)
READER_STEPS = (12, 16, 20, 24, 40)
OPTIONS.update(
    {
        shortened(name, n): replace(OPTIONS[name], steps=n)
        for name in BASE_OPTIONS
        for n in READER_STEPS
        if n != OPTIONS[name].steps
    }
)


def stamp(method, variant):
    root = Path(__file__).resolve().parents[2]
    sources = [root / "experiments/budget/engine.py"]
    if variant:
        sources += [root / "pilotbind/lite" / f for f in ("codec.py", "projection.py", "backend.py")]
    if isinstance(variant, shaping.Measured):
        sources += [root / "pilotbind/lite" / f for f in ("subbands.py", "response.py")]
        sources.append(root / "experiments/budget/shaping.py")
    if isinstance(variant, calibrated.Calibrated):
        sources += [root / "pilotbind/lite/calibration.py", root / "experiments/budget/calibrated.py"]
    return digest(
        {
            "base": fingerprint("test"),
            "implementation": fingerprint_files(sources),
            "variant": asdict(variant) if variant else None,
            "method": method,
        }
    )


def run():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("methods", nargs="+", choices=(*OPTIONS, *BASES))
    cli.add_argument("--wait", type=int, default=0)
    cli.add_argument("--tune", action="store_true")
    cli.add_argument("--first", type=int, default=0)
    cli.add_argument("--stop", type=int, default=32)
    args = cli.parse_args()
    os.umask(0o077)
    if "seal" in args.methods and len(args.methods) > 1:
        cli.error("Run SEAL in its own process")
    if args.tune:
        from .panel import read

        rows = read(args.work, "tune")
    else:
        rows = prompts(args.work.parent / "frontier", "dev")
    if not 0 <= args.first < args.stop <= len(rows) or args.first % 4 or args.stop % 4:
        cli.error("Specify a complete development range")
    directory = args.work / ("tune" if args.tune else "dev")
    methods = [(m, OPTIONS.get(m), stamp(m, OPTIONS.get(m))) for m in args.methods]
    ready(args.wait)
    b = LiteBackend(Assets.from_env(transfer=True, instance_only=args.methods == ["seal"]))
    for method, variant, release in methods:
        s = calibrated.system_for(method, b, variant)
        execute(s, rows[args.first : args.stop], directory, release)
        del s
        b.torch.cuda.empty_cache()


if __name__ == "__main__":
    run()
