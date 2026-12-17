"""Numeric evidence only. Validate timing, calibration, RGB identities and paired queries."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from experiments.frontier import points
from experiments.frontier.inputs import panel
from experiments.frontier.quality import verify as verify_quality
from experiments.frontier.suite import QUERY, digest, load

from . import benchmark, quality
from .engine import score_file, validate
from .panel import public
from .protocol import ARMS, CANDIDATE, EXTERNAL, REFERENCE, arm, lock, protocol
from .select import choice, negative_point

GROUPS = ("test", "negative", "calibration")
SCHEDULE = {4: 40, 1: 10}


def scope(primary):
    """The primary family is indivisible. The full archive also includes both legacy issuers."""
    return (*EXTERNAL, CANDIDATE) if primary else ARMS


def check_observations(method, part, batches):
    return check_batches(method, part, batches, *arm(method))


def check_batches(method, part, batches, stamp, variant):
    rows = panel()["null_cal"] if part == "calibration" else public()[part]
    if len(batches) * 4 != len(rows):
        raise ValueError("Unexpected number of batches")
    all_queries = []
    for j, data in enumerate(batches):
        group = rows[j * 4 : j * 4 + 4]
        verify = validate(data, method, variant, group, stamp, null=part != "test")
        if not verify["device"]["gpu"].startswith("GPU-") or "reused_render" in verify:
            raise ValueError("Unexpected timing route")
        for r in data["scores"]:
            if not all(len(r[k]) == 64 and len(bytes.fromhex(r[k])) == 32 for k in ("query", "trace")):
                raise ValueError("Invalid evidence digest")
        if part == "test":
            times = data["runtime"]
            for t in QUERY:
                if not 0 < times[t]["verify"] or not 0 < times[t]["render"] or times[t]["peak"] <= 0:
                    raise ValueError("Invalid time or allocation")
            clean = times["clean"]
            if clean["issue_peak"] <= 0 or len(clean["attack_trace"]) != 4:
                raise ValueError("Missing issuance or rewrite evidence")
            short = variant is not None and variant.steps < 50
            if ("attack_only" in clean) != short:
                raise ValueError("The rewrite must always use a 50-step trace")
            if not short and clean["attack_trace"] != [x["trace"] for x in data["scores"][:4]]:
                raise ValueError("Unexpected rewrite endpoint")
        all_queries.extend(data["scores"])
    return all_queries


def alignment(method, batches, signed):
    return check_alignment(method, batches, signed, quality.signature(method)[0])


def check_alignment(method, batches, signed, stamp):
    rows = public()["test"]
    if len(batches) * 4 != len(rows):
        raise ValueError("Incomplete CLIP evidence")
    values = []
    lookup = {(r["position"], r["task"]): r["query"] for r in signed}
    for j, batch in enumerate(batches):
        group = rows[j * 4 : j * 4 + 4]
        records = verify_quality(batch, group, method, stamp)
        for r in records:
            if method != "unsigned" and r["query"] != lookup[r["position"], r["task"]]:
                raise ValueError("Quality and verification pixels differ")
            if r["task"] == "clean" and not math.isclose(r["clean_image"], 1, abs_tol=1e-5):
                raise ValueError("Unnormalized CLIP feature")
        values.extend(records)
    return values


def timing(work, *, primary=False):
    assembled = {}
    for batch in SCHEDULE:
        f = benchmark.directory(work, batch, primary)
        assembled[str(batch)] = {
            "card": load(f / "card.json"),
            "runs": {m: [load(f / f"{m}-{k}.json") for k in range(2)] for m in scope(primary)},
        }
    return assembled


def check_timing(table, *, primary=False):
    if set(table) != set(map(str, SCHEDULE)):
        raise ValueError("Missing single-image or batch timing")
    cards = {(v["card"]["uuid"], v["card"]["model"], v["card"]["torch"]) for v in table.values()}
    if len(cards) != 1:
        raise ValueError("The single-image and batch runs must share one timing environment")
    for batch, n in SCHEDULE.items():
        data = table[str(batch)]
        device = data["card"]["uuid"]
        if set(data["runs"]) != set(scope(primary)) or data["card"]["batch"] != batch:
            raise ValueError("Incomplete timing study")
        for method, entries in data["runs"].items():
            stamp, _ = arm(method)
            if len(entries) != 2:
                raise ValueError("Missing reverse-order replicate")
            for k, row in enumerate(entries):
                benchmark.check(row, method, stamp, k * 40, n, batch, device)


def devices(data, *, primary=False):
    """Require the identical physical device on each batch in the declared comparison."""
    methods = scope(primary)
    if not set(methods) <= data.keys():
        raise ValueError("Incomplete declared comparison")
    first = [r["device"]["gpu"] for r in data[methods[0]]["test"]]
    if len(first) != 125 or any(
        [r["device"]["gpu"] for r in data[m]["test"]] != first for m in methods[1:]
    ):
        raise ValueError("Unpaired test GPU assignments")
    cards = dict.fromkeys(first)
    return {gpu: str(i) for i, gpu in enumerate(cards, 1)}


def audit(data, *, primary=False):
    methods = scope(primary)
    if set(data) != set(methods) | {"unsigned", "timing", "calibrated"}:
        raise ValueError("Unexpected groups in numeric archive")
    check_timing(data["timing"], primary=primary)
    devices(data, primary=primary)
    calibration_queries = negative_queries = negative_traces = None
    for m in methods:
        group = data[m]
        if set(group) != {*GROUPS, "quality"}:
            raise ValueError("Unexpected evidence components")
        signed = check_observations(m, "test", group["test"])
        negatives = check_observations(m, "negative", group["negative"])
        alignment(m, group["quality"], signed)
        if m == CANDIDATE:
            calibration = check_observations(m, "calibration", group["calibration"])
            expected = negative_point(calibration, *arm(m))
            if expected != data["calibrated"]:
                raise ValueError("Lite calibration does not reproduce")
        else:
            calibration = group["calibration"]
            chosen = {"signature": REFERENCE, **points.choose(m, calibration)}
            if {**chosen, "digest": digest(chosen)} != protocol()["reference_points"][m]:
                raise ValueError("Baseline calibration does not reproduce")
        cal = [r["query"] for r in calibration]
        neg = [r["query"] for r in negatives]
        traces = [r["trace"] for r in negatives]
        if negative_queries is None:
            calibration_queries, negative_queries, negative_traces = cal, neg, traces
            if len(set(cal + neg)) != 2000:
                raise ValueError("Duplicate negative images")
        if cal != calibration_queries or neg != negative_queries:
            raise ValueError("Unpaired unmarked controls")
        if m != CANDIDATE and negative_traces != traces:
            raise ValueError("Inconsistent shared control inversions")
    alignment("unsigned", data["unsigned"], [])
    return data


def assemble(work, *, primary=False):
    def series(directory, m, n):
        return [load(score_file(work / directory, m, i)) for i in range(0, n, 4)]

    data = {}
    for m in (*scope(primary), "unsigned"):
        measured = [load(quality.file(work, m, i)) for i in range(0, 500, 4)]
        if m == "unsigned":
            data[m] = measured
            continue
        calibration = (
            series("calibration", m, 1000)
            if m == CANDIDATE
            else points.collect(work.parent / "frontier", m, "null_cal", REFERENCE)
        )
        data[m] = {
            "test": series("test", m, 500),
            "negative": series("negative", m, 1000),
            "calibration": calibration,
            "quality": measured,
        }
    data["timing"] = timing(work, primary=primary)
    data["calibrated"] = load(work / "calibrated.json")
    return audit(data, primary=primary)


def index(data):
    info = {
        "protocol": digest(protocol()),
        "release": digest(choice()[0]),
        "objects": {k: digest(v) for k, v in data.items()},
    }
    return {**info, "digest": digest(info)}


def clean(data):
    """Block text and private fields in records intended to leave the host."""
    if isinstance(data, dict):
        if set(data) & {
            "text",
            "target_text",
            "prompt",
            "prompt_ids",
            "secret",
            "master",
            "private",
            "image",
            "latents",
            "weights",
            "intercept",
            "pixels",
        }:
            raise ValueError("Unexpected private field in numerical export")
        for v in data.values():
            clean(v)
    elif isinstance(data, (list, tuple)):
        for v in data:
            clean(v)


def read(folder, *, primary=False):
    parts = (*scope(primary), "unsigned", "timing", "calibrated")
    data = {k: load(folder / (k + ".json.gz")) for k in parts}
    if load(folder / "index.json") != index(data):
        raise ValueError("Changed comparison archive")
    return audit(data, primary=primary)


def write(folder, data, *, primary=False):
    audit(data, primary=primary)
    clean(data)
    for k, obj in data.items():
        lock(folder / (k + ".json.gz"), obj)
    lock(folder / "index.json", index(data))
    if read(folder, primary=primary) != data:
        raise ValueError("Could not round-trip numeric archive")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--from-work", type=Path)
    cli.add_argument("--primary", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    if args.from_work:
        write(args.folder, assemble(args.from_work, primary=args.primary), primary=args.primary)
    print("verified", index(read(args.folder, primary=args.primary))["digest"])


if __name__ == "__main__":
    main()
