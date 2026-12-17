"""Independent working points from unmarked calibration controls and, for geometry, clean positives."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.sd21.protocol import digest

from .controls import BATCH
from .suite import (
    FAMILY,
    family,
    fingerprint,
    load,
    name,
    origin,
    population,
    save_once,
    validate_record,
)


def collect(work, method, phase, signature, *, stop=None):
    rows = population(method, phase)
    n = len(rows) if stop is None else stop
    if not 0 < n <= len(rows) or n % BATCH:
        raise ValueError("Incomplete panel boundary")
    output = []
    for first in range(0, n, BATCH):
        group = rows[first : first + BATCH]
        record = load(name(work, phase, method, first))
        output.extend(validate_record(record, method, group, signature))
    return sorted(output, key=lambda r: (r["position"], r["task"]))


def fitted_state(method):
    if FAMILY[method] != "eigen":
        return {}
    from .eigen_fit import FITTED
    from .eigen_prepare import signature

    state = load(FITTED)
    if state["preparation"] != signature():
        raise ValueError("Unrecognized independent fitting data")
    return {"receiver_digest": digest(state)}


def choose(method, negative, clean=None):
    if len(negative) != 1000 or [r["position"] for r in negative] != list(range(1000)):
        raise ValueError("The full, ordered unmarked calibration split is required")
    if any(r["task"] != "unmarked" for r in negative):
        raise ValueError("Unexpected query in negative calibration")
    values = [r["raw"] for r in negative]
    module = family(method)
    positive_cal = FAMILY[method] in {"geometry", "semantic"}
    if positive_cal:
        if clean is None or len(clean) != 80 or any(v["task"] != "clean" for v in clean):
            raise ValueError("The model needs the 80 clean calibration observations")
        if [r["position"] for r in clean] != list(range(80)):
            raise ValueError("Duplicated calibration observations")
        positives = [{**r["raw"], "_task": "clean"} for r in clean]
        matched = module.calibrate(method, values, positives)
        native = (
            module.calibrate(method, values, positives, native=True)
            if FAMILY[method] == "semantic"
            else matched
        )
    else:
        if clean is not None:
            raise ValueError("Unexpected positive labels for fixed or null-only calibration")
        matched = module.calibrate(method, values)
        native = (
            module.calibrate(method, values, native=True)
            if FAMILY[method] in {"eigen", "law"}
            else None
        )
    counts = {}
    for mode, limit in [("native", native), ("matched", matched)]:
        hits = [int(module.classify(method, r, limit) == "W") for r in values]
        counts[mode] = {
            "n": len(hits),
            "natural": sum(hits[:500]),
            "generated": sum(hits[500:]),
            "pass": sum(hits),
        }
    return {
        "method": method,
        **fitted_state(method),
        "native": native,
        "matched": matched,
        "null_counts": counts,
        "within_cap": counts["matched"]["pass"] <= 5,
        "null_digest": digest(negative),
        "clean_digest": digest(clean) if positive_cal else None,
    }


def derive(work, method, signature):
    negative = collect(work, method, "null_cal", signature)
    clean = None
    if FAMILY[method] in {"geometry", "semantic"}:
        clean = [r for r in collect(work, method, "cal", signature) if r["task"] == "clean"]
    point = {"signature": signature, **choose(method, negative, clean)}
    if FAMILY[method] == "pgid":
        raw = load(work / "points" / f"{origin(method)}.json")
        if point["matched"] != raw["matched"] or raw["signature"] != signature:
            raise ValueError("PGID points differ from the shared carrier")
    return {**point, "digest": digest(point)}


def verify(point, method, signature):
    if (
        point["signature"] != signature
        or point["method"] != method
        or any(point.get(k) != v for k, v in fitted_state(method).items())
        or point["digest"] != digest({k: v for k, v in point.items() if k != "digest"})
    ):
        raise ValueError("Calibration record mismatch")
    return point


def freeze(work, method, signature):
    spec = derive(work, method, signature)
    path = work / "points" / f"{method}.json"
    if path.exists():
        if spec != load(path):
            raise ValueError("A frozen operating point cannot be replaced")
    else:
        save_once(path, spec)
    return spec


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("methods", nargs="+", choices=list(FAMILY))
    args = cli.parse_args()
    signature = fingerprint("null_cal")
    for method in args.methods:
        point = freeze(args.work, method, signature)
        print(method, point["matched"], point["null_counts"], point["within_cap"])


if __name__ == "__main__":
    main()
