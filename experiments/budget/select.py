"""Freeze a single tune-panel choice and verify the independent calibration gate."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from experiments.frontier.inputs import panel
from experiments.frontier.points import collect
from experiments.frontier.suite import load
from experiments.sd21.protocol import digest
from pilotbind.lite.api import VERSION, Policy

from .calibrated import verdict
from .develop import OPTIONS, stamp
from .diagnose import summary
from .engine import score_file, validate
from .panel import public
from .protocol import CANDIDATE, CHOICE, REFERENCE, arm, lock, protocol

POLICY = Path(__file__).resolve().parents[2] / "pilotbind/lite/policy.json"


def policy(variant):
    payload = json.loads(json.dumps(asdict(variant), allow_nan=False))
    Policy.from_dict(payload)
    return {"version": VERSION, "variant": payload}


def package(name, variant, tune):
    if tune["n"] != len(public()["tune"]) or tune["variant"] != name:
        raise ValueError("Incomplete development record")
    return {
        "protocol": digest(protocol()),
        "candidate": CANDIDATE,
        "name": name,
        "policy": policy(variant),
        "implementation": stamp(name, variant),
        "tuning": tune,
    }


def register(work, name):
    candidate = OPTIONS[name]
    evidence = summary(work, "tune", name, candidate, count=80)
    evidence["batches"] = digest(
        [load(score_file(work / "tune", name, i))["digest"] for i in range(0, 80, 4)]
    )
    if getattr(candidate, "response", None) is not None:
        from .screen import choose

        decision = choose(work)
        if name != decision["selected"] or evidence["batches"] != decision["tune"][name]["batches"]:
            raise ValueError("Proposed release differs from the paired tuning decision")
        evidence["selection"] = digest(decision)
    release = package(name, candidate, json.loads(json.dumps(evidence, allow_nan=False)))
    lock(work / "choice.json", release)
    lock(work / "policy.json", release["policy"])
    return release


@lru_cache(maxsize=1)
def choice():
    record = load(CHOICE)
    settings = Policy.from_dict(record["policy"]["variant"])
    variant = OPTIONS[record["name"]]
    if settings != Policy.from_dict(asdict(variant)):
        raise ValueError("Unexpected configuration for registered candidate")
    if record != package(record["name"], variant, record["tuning"]) or record["policy"] != load(POLICY):
        raise ValueError("Release and registered Lite policy disagree")
    return record, variant


def negative_point(observed, signature, variant):
    if len(observed) != 1000 or [r["position"] for r in observed] != list(range(1000)):
        raise ValueError("Missing independent calibration data")
    if any(r["task"] != "unmarked" for r in observed):
        raise ValueError("Unexpected calibration input")
    yes = [verdict(r["raw"], variant)[0] == "W" for r in observed]
    return {
        "signature": signature,
        "sample": digest(observed),
        "queries": digest([r["query"] for r in observed]),
        "n": len(yes),
        "natural": sum(yes[:500]),
        "generated": sum(yes[500:]),
        "pass": sum(yes),
        "within_cap": sum(yes) <= 5,
    }


def calibration(work):
    signature, variant = arm(CANDIDATE)
    rows = panel()["null_cal"]
    scores = []
    for i in range(0, len(rows), 4):
        data = load(score_file(work / "calibration", CANDIDATE, i))
        scores.extend(
            validate(data, CANDIDATE, variant, rows[i : i + 4], signature, null=True)["scores"]
        )
    point = negative_point(scores, signature, variant)
    expected = collect(work.parent / "frontier", "pilotbind", "null_cal", REFERENCE)
    if [s["query"] for s in expected] != [s["query"] for s in scores]:
        raise ValueError("Different calibration controls across methods")
    lock(work / "calibrated.json", point)
    return point


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cmd = cli.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--choice", choices=tuple(OPTIONS))
    cmd.add_argument("--calibrated", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    if args.choice:
        result = register(args.work, args.choice)
        print("registered", result["name"], digest(result), result["policy"])
    else:
        print("calibration", calibration(args.work))


if __name__ == "__main__":
    main()
