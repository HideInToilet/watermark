"""Run deterministic numerical evidence checks, with all image inference excluded."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pilotbind.cli import info
from pilotbind.decision import N, W

from .coverage import LEVELS, POLICY, SEED
from .sd21 import replay as pilot
from .sd21.archive import HOME, require, sha
from .sd21.protocol import hash_bytes
from .sd21.run import code_digest

EVIDENCE = HOME / "evidence"
SYNTHETIC_SHA = "88ad1e1eecd4c0cbf63f153f35d28f9d29344d7f128349d03089778b469c2e04"


def synthetic(path: Path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    require(hash_bytes(raw) == SYNTHETIC_SHA, "Simulation archive changed")
    doc = json.loads(raw)
    require(
        doc["policy_sha256"] == hash_bytes(POLICY.read_bytes().replace(b"\r\n", b"\n")),
        "Simulation calibration changed",
    )
    require((doc["keys"], doc["per_key"], doc["seed"]) == (8, 512, SEED), "Wrong simulation panel")
    planned = {(i, c, t) for i in range(doc["keys"]) for c in ("similar", "boundary") for t in LEVELS}
    seen = set()
    for row in doc["results"]:
        seen.add((row["key"], row["case"], row["signal"]))
        require(
            sum(row["outcomes"].values()) == row["trials"] == doc["per_key"], "Missing blind trials"
        )
        for result in row["coverage"].values():
            n = result["n"]
            require(
                0 <= result["before"] <= result["after"] <= n == row["outcomes"].get("scored", 0),
                "Coverage denominators differ",
            )
    require(len(seen) == len(doc["results"]) and seen == planned, "Incomplete simulation panel")
    print("Simulation archive and conditional denominators", sum(r["trials"] for r in doc["results"]))


def smoke(path):
    row = json.loads(path.read_bytes())
    require(
        row["method"] == info() and row["code"] == code_digest(),
        "CLI receipt does not match the method",
    )
    require(sha(row["png_sha256"]) and row["index"] == row["right_key"]["index"], "Index check failed")
    require(
        row["right_key"]["verdict"] == W
        and row["wrong_key"]["verdict"] == N
        and row["wrong_key"]["index"] is None,
        "Unexpected CLI decisions",
    )
    print("CLI receipt", row["right_key"]["verdict"], row["wrong_key"]["verdict"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pilot-only", action="store_true", help="check only the initial image and synthetic studies"
    )
    args = parser.parse_args()
    synthetic(EVIDENCE / "synthetic.json")
    pilot.publish(pilot.compute(), EVIDENCE, True)
    if args.pilot_only:
        return
    from . import decision_tables, mechanism, trajectory_tables
    from .confirm import diagnostics, fidelity, final, replay

    for mod in (replay, final):
        pilot.publish(mod.compute(), mod.DEST, True)
        doc = diagnostics.compute(mod.DEST.name)
        pilot.publish({"diagnostics.json": replay.packed(doc)}, mod.DEST, True)
    pilot.publish(fidelity.compute(), fidelity.DEST, True)
    pilot.publish(decision_tables.compute(), HOME / "figures", True)
    pilot.publish(trajectory_tables.compute(), HOME / "figures", True)
    pilot.publish(mechanism.compute(), HOME / "figures", True)
    smoke(EVIDENCE / "holdout" / "cli.json")
    print("All numerical evidence, selected method and decision tables verified")


if __name__ == "__main__":
    main()
