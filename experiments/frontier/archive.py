"""Portable, query-level evidence for a completed paired study.

The archive contains numerical measurements, RGB and inversion hashes, working
points, cost and quality observations. It never stores images, prompts or keys.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

from experiments.sd21.protocol import digest

from . import points, quality, witness
from .controls import BATCH
from .expanded import entire
from .inputs import PANEL_SHA
from .study import CATALOGS, GROUPS, POSITIVE_CAL, require_points
from .suite import (
    DERIVED,
    FAMILY,
    OBSERVATIONS,
    STUDY,
    can_identify,
    can_report,
    family,
    fingerprint,
    load,
    name,
    origin,
    population,
    save_once,
    tasks_for,
    validate_record,
)

FORMAT = "frontier-numeric-1"
HEX = re.compile(r"[a-f0-9]{64}")


def phases(method):
    return ("null_cal", "null_test", "test") + (("cal",) if method in POSITIVE_CAL else ())


def exact_file(path, data):
    if not path.exists():
        save_once(path, data)
    if load(path) != data:
        raise ValueError(f"An existing evidence file differs: {path}")


def assemble(work, method, *, with_quality=True):
    parts = {}
    if method != "unsigned":
        parts["point"] = load(work / "points" / f"{method}.json")
        for phase in phases(method):
            parts[phase] = [
                load(name(work, phase, method, i))
                for i in range(0, len(population(method, phase)), BATCH)
            ]
    if with_quality and method not in DERIVED:
        parts["quality"] = [
            load(work / "quality" / "test" / method / f"{i:04d}.json.gz")
            for i in range(0, len(population(method, "test")), BATCH)
        ]
    return parts


def validate_runtime(record):
    fields = record["runtime"]
    m, phase = record["method"], record["phase"]
    if set(fields) != {"wall", *tasks_for(m, phase)} or not math.isfinite(fields["wall"]):
        raise ValueError("Missing runtime components")
    for task, cost in fields.items():
        if task == "wall":
            continue
        if "read" not in cost or any(not math.isfinite(x) or x < 0 for x in cost.values()):
            raise ValueError("Invalid time measurement")
        if task not in ("unmarked", "wrong_key"):
            if m in DERIVED and not cost.get("cache"):
                raise ValueError("Verification-only arm generated new images")
            if not cost.get("cache"):
                if not {"generate", "invert"} <= cost.keys():
                    raise ValueError("Generation or inversion time missing")
                if task == "clean" and FAMILY[m] == "semantic":
                    if cost["draws"] != int(m.removeprefix("semantic")):
                        raise ValueError("Unexpected draw count")
                    if min(cost["select_seconds"], cost["draw_seconds"]) < 0:
                        raise ValueError("Invalid cost")


def verified_batches(records, method, phase, stamp):
    table = population(method, phase)
    if len(records) * BATCH != len(table):
        raise ValueError("Truncated observation set")
    rows = []
    for first, record in zip(range(0, len(table), BATCH), records, strict=True):
        group = table[first : first + BATCH]
        batch = validate_record(record, method, group, stamp)
        validate_runtime(record)
        for item in batch:
            if not HEX.fullmatch(item["trace"]) or not HEX.fullmatch(item["query"]):
                raise ValueError("Expected SHA-256 observation hashes")
            if can_identify(method):
                idx = item["raw"]["index_hat"]
                if idx is not None and (type(idx) is not int or not 0 <= idx < 2**32):
                    raise ValueError("Invalid recovered identifier")
        rows.extend(batch)
    return sorted(rows, key=lambda r: (r["position"], r["task"]))


def identifier(item):
    return item["position"], item["task"]


def signatures(rows):
    return {identifier(v): (v["query"], v["trace"]) for v in rows}


def compare_shared(base, derived, method):
    if signatures(base) != signatures(derived):
        raise ValueError(f"Different RGB or trajectory for {method}")
    if FAMILY[method] == "pgid":
        for r, d in zip(base, derived, strict=True):
            if d["raw"]["before"] != r["raw"] or d["raw"]["index_hat"] != r["raw"]["index_hat"]:
                raise ValueError("PGID-F changed the first-pass detector")
    if method == "law_circular" and [v["raw"] for v in base] != [v["raw"] for v in derived]:
        raise ValueError("Changed angular votes")


def verified_alignment(groups, method, stamp, scores=None):
    table = population(method, "test")
    if len(groups) * BATCH != len(table):
        raise ValueError("Truncated alignment data")
    refs = signatures(scores) if scores is not None else None
    output = {}
    for j, record in zip(range(0, len(table), BATCH), groups, strict=True):
        rows = quality.verify(record, table[j : j + BATCH], method, stamp)
        for item in rows:
            k = identifier(item)
            if k in output or not HEX.fullmatch(item["query"]):
                raise ValueError("Duplicate or malformed alignment row")
            if refs is not None and refs[k][0] != item["query"]:
                raise ValueError("The photographed query differs from the alignment input")
            if item["task"] == "clean" and abs(item["clean_image"] - 1.0) > 2e-5:
                raise ValueError("Incorrect image self-similarity")
            output[k] = item
    return output


def rebuild_point(method, data, stamp):
    needs = FAMILY[method] in {"geometry", "semantic"}
    clean = data["cal"] if needs else None
    spec = {"signature": stamp, **points.choose(method, data["null_cal"], clean)}
    return {**spec, "digest": digest(spec)}


def decision(method, row, threshold):
    raw = row["raw"]
    label = family(method).classify(method, raw, threshold)
    if label not in {"W", "N", "F", "U"} or (not can_report(method) and label in ("F", "U")):
        raise ValueError("Unknown verdict")
    if label == "W" and can_identify(method) and raw["index_hat"] is None:
        raise ValueError("Missing identifier on acceptance")
    return label


def subject(method, parts, stamp, *, with_quality=True):
    expected = {*phases(method), "point"}
    if with_quality and method not in DERIVED:
        expected.add("quality")
    if set(parts) != expected:
        raise ValueError(f"Unexpected phases for {method}")
    data = {p: verified_batches(parts[p], method, p, stamp) for p in phases(method)}
    point = points.verify(parts["point"], method, stamp)
    if rebuild_point(method, data, stamp) != point:
        raise ValueError(f"Recomputed thresholds disagree for {method}")
    for phase in ("null_test", "test"):
        for r in data[phase]:
            for mode in ("native", "matched"):
                decision(method, r, point[mode])
    if with_quality and method not in DERIVED:
        data["quality"] = verified_alignment(parts["quality"], method, stamp, data["test"])
    data["runtime"] = {p: [x["runtime"] for x in parts[p]] for p in phases(method)}
    data["point"] = point
    return data


def validate_all(study, index, stamp, group="full"):
    methods = GROUPS[group]
    if set(study) != set(methods):
        raise ValueError("A complete paired study is required")
    target = {"signature": stamp, "points": {m: study[m]["point"]["digest"] for m in methods}}
    if target != index:
        raise ValueError("The operating points differ from the pre-test catalog")
    reference = study["gspp"]
    for p in ("null_cal", "null_test"):
        values = signatures(reference[p])
        if len(values) != 1000:
            raise ValueError("Incomplete negative controls")
        for m in methods:
            if signatures(study[m][p]) != values:
                raise ValueError(f"Changed negative control for {m}")
    receipts = {
        m: {v["position"]: v["issuance"] for v in study[m]["test"] if v["task"] == "clean"}
        for m in witness.ISSUERS
    }
    for i, row in enumerate(entire()):
        base = witness.carrier(row)
        for m in witness.ISSUERS:
            witness.verify(m, row, receipts[m][i], base)
    for m in (k for k in DERIVED if k in study):
        base = study[origin(m)]
        for p in phases(m):
            compare_shared(base[p], study[m][p], m)
        if FAMILY[m] == "pgid" and base["point"]["matched"] != study[m]["point"]["matched"]:
            raise ValueError("PGID-F and carrier calibration differ")
    if set(reference["runtime"]["test"][0]) != {*OBSERVATIONS, "wall"}:
        raise ValueError("Missing primary time records")


def filename(directory, method):
    return directory / "observations" / (method + ".json.gz")


def peaks(work, methods):
    """Retain only completed main-study test memory totals, including shared backends."""
    line = re.compile(r"^complete ([a-z0-9_]+) test (\d+) peak_bytes (\d+)\s*$")
    summary = {m: [] for m in methods}
    for file in sorted((work / "logs").glob("*.log")):
        with file.open(encoding="utf-8", errors="replace") as f:
            for item in f:
                match = line.match(item)
                if match and match[1] in methods:
                    n, peak = int(match[2]), int(match[3])
                    summary[match[1]].append({"segment": n, "bytes": peak})
    return summary


def pack(work, directory, group="full"):
    stamp = fingerprint("test")
    require_points(work, stamp, group)
    methods = GROUPS[group]
    catalog = CATALOGS[group]
    interim = group != "full"
    header = {
        "format": FORMAT,
        "study": STUDY,
        "panel": PANEL_SHA,
        "signature": stamp,
        "group": group,
        "expanded": digest(entire()),
        "calibrated": load(work / catalog),
        "test_peak": peaks(work, methods),
        "observations": {},
    }
    for m in methods if interim else (*methods, "unsigned"):
        parts = assemble(work, m, with_quality=not interim)
        path = filename(directory, m)
        exact_file(path, parts)
        header["observations"][m] = digest(parts)
        print("packed", m, path.stat().st_size, flush=True)
    meta = {**header, "digest": digest(header)}
    exact_file(directory / "study.json", meta)
    return meta["digest"]


def read(directory):
    stamp = fingerprint("test")
    header = load(directory / "study.json")
    group = header["group"]
    interim = group != "full"
    methods = GROUPS[group]
    files = methods if interim else (*methods, "unsigned")
    if (
        header["digest"] != digest({k: v for k, v in header.items() if k != "digest"})
        or header["format"] != FORMAT
        or header["study"] != STUDY
        or header["panel"] != PANEL_SHA
        or header["signature"] != stamp
        or header["group"] not in GROUPS
        or header["expanded"] != digest(entire())
        or set(header["observations"]) != set(files)
        or set(header["test_peak"]) != set(methods)
    ):
        raise ValueError("Unrecognized study archive")
    study = {}
    unsigned = {}
    for m in files:
        parts = load(filename(directory, m))
        if digest(parts) != header["observations"][m]:
            raise ValueError(f"Changed observation file for {m}")
        if m == "unsigned":
            unsigned = verified_alignment(parts["quality"], m, stamp)
        else:
            study[m] = subject(m, parts, stamp, with_quality=not interim)
    validate_all(study, header["calibrated"], stamp, group)
    return header, study, unsigned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--from-work", type=Path)
    parser.add_argument("--group", choices=tuple(GROUPS), default="full")
    args = parser.parse_args()
    if args.from_work:
        pack(args.from_work, args.directory, args.group)
    header, study, unsigned = read(args.directory)
    signed = sum(len(d["test"]) for d in study.values())
    unmarked = sum(len(d["null_test"]) for d in study.values())
    print(
        "verified",
        header["digest"],
        len(study),
        "configurations",
        signed,
        "signed queries",
        unmarked,
        "negative queries",
        len(unsigned),
        "CLIP references",
    )


if __name__ == "__main__":
    main()
