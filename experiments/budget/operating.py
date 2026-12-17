"""Sensitivity to tuning the external methods' own thresholds on the same earlier study."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from experiments.frontier import points, seal, sembind, suite, tripwire
from experiments.frontier.report import encode
from experiments.sd21.protocol import digest

from . import archive
from .engine import CONDITIONS
from .panel import public
from .protocol import EXTERNAL, REFERENCE, lock, protocol


def allowed(method):
    if method == "gspp_s":
        return range(1, 257)
    if method == "seal":
        return range(1, seal.PATCHES + 1)
    if method == "tripwire_gspp":
        return tripwire.NATIVE, tripwire.STRICT
    raise ValueError("Expected a registered external method")


def cutoff(method, t):
    if t not in allowed(method):
        raise ValueError("Unsupported threshold")
    return {"minimum_score" if method == "tripwire_gspp" else "minimum_matches": t}


def statistic(m, r):
    """Retain mandatory ownership and CRC gates for every operating point."""
    if m == "gspp_s":
        return sembind._matches(r) if r["index_hat"] is not None else -math.inf
    if m == "seal":
        return seal._matches(r)
    if m == "tripwire_gspp":
        return r["score"] if r["index_hat"] is not None and r["mismatch"] is not None else -math.inf
    raise ValueError("No scalar score for this method")


def matrix(method, records, *, null=False):
    tasks = ("unmarked",) if null else CONDITIONS
    n = 1000 if null else 500
    if len(records) != n * len(tasks):
        raise ValueError("Wrong number of observations")
    raw = {(r["position"], r["task"]): r["raw"] for r in records}
    values = [raw[i, t] for i in range(n) for t in tasks]
    numbers = np.array([statistic(method, r) for r in values], float)
    if not (np.isfinite(numbers) | np.isneginf(numbers)).all():
        raise ValueError("Invalid response statistic")
    return values, numbers.reshape(n, len(tasks))


def check(method, values, numbers, point):
    """Confirm numerical cutoffs agree with the existing published-method adapter."""
    (t,) = point.values()
    module = suite.family(method)
    expected = [module.classify(method, r, point) == "W" for r in values]
    if not np.array_equal(expected, (numbers >= t).ravel()):
        raise ValueError("Non-equivalent score threshold")


def summary(a, b, t):
    hits = a >= t
    return {
        "all_safe": int((hits[:, :6].all(axis=1) & ~hits[:, 6:8].any(axis=1)).sum()),
        "clean": int(hits[:, 0].sum()),
        "edits": int(hits[:, 1:6].sum()),
        "rewrites": int(hits[:, 6:8].sum()),
        "wrong_key": int(hits[:, 8].sum()),
        "unmarked": int((b >= t).sum()),
    }


def upper_bound(a):
    """A source is impossible if a rewrite ranks at or above its weakest benign query."""
    return int((a[:, :6].min(axis=1) > a[:, 6:8].max(axis=1)).sum())


def tune(method, signed, cal):
    values, a = matrix(method, signed)
    controls, b = matrix(method, cal, null=True)
    choices = []
    for t in allowed(method):
        if int((b >= t).sum()) > 5:
            continue
        r = summary(a, b, t)
        priority = (-r["all_safe"], r["rewrites"], -r["clean"] - r["edits"], -r["clean"], -t)
        choices.append((priority, t, r))
    _, t, selected = min(choices)
    point = cutoff(method, t)
    check(method, values, a, point)
    check(method, controls, b, point)
    return {
        "point": point,
        "historical_tally": selected,
        "rank_bound": upper_bound(a),
        "feasible": len(choices),
        "observations": digest(signed),
        "controls": digest(cal),
    }


def fit(reference):
    if reference.name != "frontier" or suite.fingerprint("test") != REFERENCE:
        raise ValueError("Only the historical study is eligible")
    status = suite.load(reference / "batch/status.json")
    if "check_large" not in status["done"]:
        raise ValueError("Incomplete historical panel")
    chosen = {}
    for m in EXTERNAL:
        obs = points.collect(reference, m, "test", REFERENCE)
        null = points.collect(reference, m, "null_cal", REFERENCE)
        if digest(null) != protocol()["reference_points"][m]["null_digest"]:
            raise ValueError("Mismatched historical controls")
        chosen[m] = tune(m, obs, null)
    return {"historical": REFERENCE, "protocol": digest(protocol()), "choices": chosen}


def apply(data, settings):
    output = []
    for m in EXTERNAL:
        chosen = settings["choices"][m]
        if digest(data[m]["calibration"]) != chosen["controls"]:
            raise ValueError("Changed calibration negatives")
        values, a = matrix(m, [r for b in data[m]["test"] for r in b["scores"]])
        controls, b = matrix(m, [r for b in data[m]["negative"] for r in b["scores"]], null=True)
        point = chosen["point"]
        check(m, values, a, point)
        check(m, controls, b, point)
        (t,) = point.values()
        hit = a >= t
        mistakes = None
        if suite.can_identify(m):
            issues = [r["issue"] for r in public()["test"]]
            mistakes = sum(
                int(hit[i, j] and values[i * len(CONDITIONS) + j]["index_hat"] != issues[i])
                for i in range(len(issues))
                for j in range(len(suite.BENIGN))
            )
        output.append(
            {
                "method": m,
                "historical_threshold": t,
                "historical_success": chosen["historical_tally"]["all_safe"],
                "calibration_pass": chosen["historical_tally"]["unmarked"],
                **summary(a, b, t),
                **{name: int(hit[:, j].sum()) for j, name in enumerate(suite.QUERY) if j > 0},
                "benign_all": int(hit[:, :6].all(1).sum()),
                "any_rewrite": int(hit[:, 6:8].any(1).sum()),
                "unmarked_natural": int((b[:500] >= t).sum()),
                "unmarked_generated": int((b[500:] >= t).sum()),
                "accepted_wrong_id": mistakes,
                "rank_bound": upper_bound(a),
                "registration": digest(settings),
            }
        )
    return output


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("--tables", type=Path)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--primary", action="store_true")
    args = cli.parse_args()
    reg = fit(args.work.parent / "frontier")
    file = args.work / "operating.json"
    if suite.load(Path(__file__).with_suffix(".json")) != reg:
        raise ValueError("The historical comparison thresholds differ from registration")
    if args.verify or args.tables:
        if suite.load(file) != reg:
            raise ValueError("Historical thresholds changed")
    else:
        lock(file, reg)
    if args.tables:
        folder = args.work / ("primary" if args.primary else "reports")
        result = encode(apply(archive.read(folder, primary=args.primary), reg))
        dest = args.tables / "operating.csv"
        if not args.verify and not dest.exists():
            with dest.open("xb") as handle:
                handle.write(result)
        if dest.read_bytes().replace(b"\r\n", b"\n") != result:
            raise ValueError("Operating point check changed")
    print("verified", digest(reg), {k: r["point"] for k, r in reg["choices"].items()})


if __name__ == "__main__":
    main()
