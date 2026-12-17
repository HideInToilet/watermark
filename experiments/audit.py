"""Run deterministic numerical evidence checks, with all image inference excluded."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pilotbind.cli import info
from pilotbind.decision import N, Policy, W

from .coverage import LEVELS, POLICY, SEED, SELECTED_POLICY, SELECTED_START
from .sd21 import replay as pilot
from .sd21.archive import HOME, require, sha
from .sd21.protocol import hash_bytes
from .sd21.run import code_digest

EVIDENCE = HOME / "evidence"
SYNTHETIC_SHA = "88ad1e1eecd4c0cbf63f153f35d28f9d29344d7f128349d03089778b469c2e04"
SELECTED_SHA = "6eb1bd0a75d24528427d2467ceab798341ff9533a624df6f887e0393d526d6d5"
TEMPLATE_SHA = "72ec5782b2d24702976c397e3e30a6a7e4a0e15a2eef063b4413baeec937d221"


def synthetic(path: Path, expected=SYNTHETIC_SHA, policy_path=POLICY, first_key=0):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    require(hash_bytes(raw) == expected, "Simulation archive changed")
    doc = json.loads(raw)
    require(
        doc["policy_sha256"] == hash_bytes(policy_path.read_bytes().replace(b"\r\n", b"\n")),
        "Simulation calibration changed",
    )
    require((doc["keys"], doc["per_key"], doc["seed"]) == (8, 512, SEED), "Wrong simulation panel")
    boundary = Policy.load(policy_path).pooled_min
    planned = {
        (first_key + i, c, t)
        for i in range(doc["keys"])
        for c in ("similar", "boundary")
        for t in LEVELS
    }
    seen = set()
    for row in doc["results"]:
        seen.add((row["key"], row["case"], row["signal"]))
        require(
            sum(row["outcomes"].values()) == row["trials"] == doc["per_key"], "Missing blind trials"
        )
        if row["case"] == "boundary":
            require(
                all(abs(v - boundary) < 1e-12 for v in row["truth"].values()),
                "Boundary differs from the calibration",
            )
        require(
            row["truth"].keys() == row["coverage"].keys()
            and 0 <= row["pilot_vetoes"] <= row["outcomes"].get("scored", 0),
            "Inconsistent scoreable outcomes",
        )
        for result in row["coverage"].values():
            n = result["n"]
            require(
                0 <= result["before"] <= result["after"] <= n == row["outcomes"].get("scored", 0),
                "Coverage denominators differ",
            )
    require(len(seen) == len(doc["results"]) and seen == planned, "Incomplete simulation panel")
    print(path.name, "blind trials", sum(r["trials"] for r in doc["results"]))
    return {r["key"] for r in doc["results"]}


def template_moments(folder):
    from .template import KEYS, TRIALS, summarize

    raw = (folder / "blocks.json").read_bytes().replace(b"\r\n", b"\n")
    require(hash_bytes(raw) == TEMPLATE_SHA, "Different blind template observations")
    blocks = json.loads(raw)
    require(
        [r["key"] for r in blocks] == list(range(KEYS)) and all(r["n"] == TRIALS for r in blocks),
        "Missing template keys or observations",
    )
    doc = summarize(blocks)
    pilot.publish({"summary.json": pilot.as_json(doc)}, folder, True)
    print("Template trial count", doc["readouts"])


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
    pilot_keys = synthetic(EVIDENCE / "synthetic.json")
    pilot.publish(pilot.compute(), EVIDENCE, True)
    if args.pilot_only:
        return
    fresh = synthetic(
        EVIDENCE / "selected-synthetic.json", SELECTED_SHA, SELECTED_POLICY, SELECTED_START
    )
    require(fresh.isdisjoint(pilot_keys), "Numerical study duplicated pilot keys")
    template_moments(EVIDENCE / "template")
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
