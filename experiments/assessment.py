"""Recount matched verification from a compact, anonymous score archive."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
from bisect import bisect_left
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence" / "assessment"
LITE, TW, SB, SEAL = METHODS = ("pilotbind_lite", "tripwire_gspp", "gspp_s", "seal")
DISPLAY = dict(zip(METHODS, ("PilotBind Lite", "Tripwire 单编码器", "SemBind GS++-S", "SEAL 基础版")))
NORMAL = ("clean", "jpeg70", "blur3", "noise001", "median7", "resize05")
EDITED = ("reprompt_sd21", "reprompt_full15")
PAIRS = tuple(i for i in range(500) if i % 20 < 4)


class Score(NamedTuple):
    label: str
    score50: float
    same_id: bool | None = None
    same_id50: bool | None = None

Bank = dict[tuple[str, int, str], Score]


def expected() -> set[tuple[str, int, str]]:
    primary = {(m, i, t) for m in METHODS for i in range(500)
               for t in (*NORMAL, *EDITED, "wrong_key")}
    nulls = {(m, i, "null_natural" if i < 500 else "null_train")
             for m in METHODS for i in range(1000)}
    imprint = {(m, i, t) for m in (LITE, TW) for i in PAIRS
               for t in ("imprint", "original", "cover")}
    return primary | nulls | imprint


def records(data: Path = DATA) -> tuple[Bank, dict[str, float]]:
    plan = json.loads((data / "design.json").read_bytes())
    raw = gzip.decompress((data / "observations.csv.gz").read_bytes())
    if plan.get("schema") != 3:
        raise ValueError("Expected scores for common Imprint evaluation")
    if hashlib.sha256(raw).hexdigest() != plan["raw_sha256"]:
        raise ValueError("Observation checksum mismatch")
    limits = plan["thresholds"]
    if set(limits) != set(METHODS) or not all(map(math.isfinite, limits.values())):
        raise ValueError("Invalid threshold bank")
    bank: Bank = {}
    for row in csv.DictReader(io.StringIO(raw.decode("ascii"))):
        key = row["method"], int(row["position"]), row["task"]
        value = row["score50"]
        if key in bank or row["label"] not in {"W", "F", "U", "N"}:
            raise ValueError(f"Duplicate or illegal decision {key}")
        if value and not math.isfinite(float(value)):
            raise ValueError("Non-finite stored score")
        traceable = key[0] in (LITE, TW) and key[2] in (*NORMAL, *EDITED)
        matches = (row["same_id"], row["same_id50"])
        if any(x not in ({"0", "1"} if traceable else {""}) for x in matches):
            raise ValueError(f"Identifier metadata inconsistent for {key}")
        ids = tuple(x == "1" if x else None for x in matches)
        bank[key] = Score(row["label"], float(value) if value else -math.inf, *ids)
    if set(bank) != expected():
        raise ValueError("Mismatched paired panel or controls")
    return bank, limits


Calibration = dict[tuple[str, str, int], float]


def old_originals(data: Path = DATA) -> Calibration:
    """Read the old originals and unmarked controls only."""
    plan = json.loads((data / "design.json").read_bytes())
    raw = gzip.decompress((data / "calibration.csv.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest() != plan["calibration_sha256"]:
        raise ValueError("Calibration checksum mismatch")
    values: Calibration = {}
    for row in csv.DictReader(io.StringIO(raw.decode("ascii"))):
        key = row["method"], row["type"], int(row["position"])
        raw_score = row["score50"]
        if key in values or (raw_score and not math.isfinite(float(raw_score))):
            raise ValueError(f"Duplicate or invalid calibration entry {key}")
        values[key] = float(raw_score) if raw_score else -math.inf
    keys = {(m, task, i) for m in METHODS for task, n in (("clean", 500), ("control", 1000))
            for i in range(n)}
    if set(values) != keys:
        raise ValueError("Calibration panel mismatch")
    return values


def clean_cutoff(originals: list[float], controls: list[float]) -> tuple[float | None, int, int | None]:
    """Largest cutoff keeping 99.5% of old originals. A failed gate is -infinity."""
    if not originals or not controls or any(
        x != -math.inf and not math.isfinite(x) for x in originals + controls
    ):
        raise ValueError("Missing panel or invalid score")
    t = sorted(originals)[len(originals) // 200]
    if not math.isfinite(t):
        return None, sum(map(math.isfinite, originals)), None
    kept = sum(s >= t for s in originals)
    erroneous = sum(s >= t for s in controls)
    return (None if erroneous else t), kept, erroneous


def clean_policy(bank: Bank, calibration: Calibration) -> list[str]:
    """Evaluate feasible clean-only cutoffs without looking at modified calibration data."""
    rows = []
    for m in METHODS:
        cutoff, kept, errors = clean_cutoff(
            [calibration[m, "clean", i] for i in range(500)],
            [calibration[m, "control", i] for i in range(1000)],
        )
        before = f"| {DISPLAY[m]} | {kept} | {errors if errors is not None else '—'} |"
        if cutoff is None:
            rows.append(f"{before} — | — | — |")
            continue
        def accepted(i: int, task: str) -> bool:
            return bank[m, i, task].score50 >= cutoff
        good = [sum(accepted(i, t) for t in NORMAL) for i in range(500)]
        bad = [sum(accepted(i, t) for t in EDITED) for i in range(500)]
        joint = sum(a == len(NORMAL) and b == 0 for a, b in zip(good, bad, strict=True))
        if any(accepted(i, "wrong_key") for i in range(500)) or any(
            accepted(i, "null_natural" if i < 500 else "null_train") for i in range(1000)
        ):
            raise ValueError(f"Revisit clean-only control counts for {m}")
        rows.append(f"{before} {sum(good)} | {sum(bad)} | {joint} |")
    return rows


def ceiling(intervals: list[tuple[float, float]]) -> tuple[int, int]:
    """For finite t, an observation is successful iff max_bad < t <= min_good."""
    usable = [(a, b) for a, b in intervals if a < b]
    starts = sorted(a for a, _ in usable)
    ends = sorted(b for _, b in usable)
    # A maximum is attained at a right endpoint. Tied starts do not count.
    best = max((bisect_left(starts, b) - bisect_left(ends, b) for b in ends), default=0)
    return best, len(usable)


def budget_limit(rewrites: list[float], controls: list[float], k: int) -> float:
    """Return the strict lower endpoint for a common threshold with zero control accepts."""
    if type(k) is not int or not 0 <= k <= len(rewrites):
        raise ValueError("Invalid rewrite budget")
    next_bad = sorted(rewrites, reverse=True)[k] if k < len(rewrites) else -math.inf
    return max(max(controls, default=-math.inf), next_bad)


def retention(bank: Bank, method: str, k: int) -> tuple[int, int]:
    """Maximize ordinary and joint accepts separately under the same empirical budget."""
    def values(i: int, names: tuple[str, ...]) -> list[float]:
        return [bank[method, i, t][1] for t in names]

    good = [values(i, NORMAL) for i in range(500)]
    bad = [values(i, EDITED) for i in range(500)]
    control = [row.score50 for (m, _, t), row in bank.items()
               if m == method and (t.startswith("null_") or t == "wrong_key")]
    if len(control) != 1500:
        raise ValueError("Missing controls")
    limit = budget_limit([s for group in bad for s in group], control, k)
    possible = sum(s > limit for group in good for s in group)
    pairs = [(max(limit, max(a)), min(b)) for a, b in zip(bad, good, strict=True)]
    return possible, ceiling(pairs)[0]


def attribution(bank: Bank, limits: dict[str, float]) -> list[str]:
    """Count source-level attribution after decisions are made.

    The deployed rule must report both conflicts explicitly. A common-budget
    cutoff has a weaker endpoint, requiring two usable below-threshold scores.
    Both require all eight identifiers to be correct.
    """
    rows = []
    for m in (LITE, TW):
        reports = []
        eligible = []
        for i in range(500):
            good = [bank[m, i, t] for t in NORMAL]
            bad = [bank[m, i, t] for t in EDITED]
            if (all(r.same_id and r.label == "W" for r in good)
                    and all(r.same_id and r.label == "F" for r in bad)):
                reports.append(i)
            if all(r.same_id50 and math.isfinite(r.score50) for r in good + bad):
                eligible.append((max(r.score50 for r in bad), min(r.score50 for r in good)))
        shared, separate = ceiling(eligible)
        fixed = sum(lo < limits[m] <= hi for lo, hi in eligible)
        rows.append(f"| {DISPLAY[m]} | {len(reports)} | {len(eligible)} | {fixed} | {shared} | {separate} |")
    return rows


def imprint_points(bank: Bank, limits: dict[str, float], calibration: Calibration) -> list[str]:
    """Replay the fixed scalar and clean-calibrated rules on the same 100 pairs.

    The earlier natural cover index is block + 25 * slot. Only the modified
    query has a newly recorded field in the compact observation archive.
    """
    rows = []
    for name in ("统一 50 步", "仅原图校准"):
        for m in (LITE, TW):
            clean = [calibration[m, "clean", i] for i in range(500)]
            controls = [calibration[m, "control", i] for i in range(1000)]
            cutoff = limits[m] if name == "统一 50 步" else clean_cutoff(clean, controls)[0]
            if cutoff is None or not math.isfinite(cutoff) or max(controls) >= cutoff:
                raise ValueError("Invalid Imprint calibration or control pass")
            flags = []
            for i in PAIRS:
                value = bank[m, i, "imprint"].score50
                if value != -math.inf and not math.isfinite(value):
                    raise ValueError("Invalid Imprint score")
                cover = i // 20 + 25 * (i % 20)
                flags.append((clean[i] >= cutoff, controls[cover] >= cutoff, value >= cutoff))
            originals, targets, edited = map(sum, zip(*flags))
            joint = sum(a and not b and not c for a, b, c in flags)
            rows.append(f"| {name} | {DISPLAY[m]} | {originals} | {targets} | {edited} | {joint} |")
    return rows


def report(bank: Bank, limits: dict[str, float]) -> list[str]:
    result = []
    for m in METHODS:
        def accept(i: int, task: str, shared: bool = True) -> bool:
            row = bank[m, i, task]
            return row.score50 >= limits[m] if shared else row.label == "W"

        def joint(i: int, shared: bool) -> bool:
            return (all(accept(i, t, shared) for t in NORMAL)
                    and not any(accept(i, t, shared) for t in EDITED))

        idx = range(500)
        intervals = [(max(bank[m, i, t][1] for t in EDITED),
                      min(bank[m, i, t][1] for t in NORMAL)) for i in idx]
        single, separate = ceiling(intervals)
        normal = sum(accept(i, t) for i in idx for t in NORMAL)
        rewrite = sum(accept(i, t) for i in idx for t in EDITED)
        fixed = sum(joint(i, True) for i in idx)
        full = sum(joint(i, False) for i in idx)
        if not fixed <= single <= separate <= len(idx):
            raise ValueError("Inconsistent threshold ceiling")
        for shared in (True, False):
            if any(accept(i, "wrong_key", shared) for i in idx) or any(
                accept(i, "null_natural" if i < 500 else "null_train", shared)
                for i in range(1000)
            ):
                raise ValueError(f"Revisit control counts for {m}")
        result.append(f"| {DISPLAY[m]} | {normal} | {rewrite} | {fixed} | {single} | {separate} | {full} |")
    for m in (LITE, TW):
        counts = [sum(bank[m, i, task][0] == "W" for i in PAIRS)
                  for task in ("original", "cover", "imprint")]
        result.append(f"| {DISPLAY[m]} | {counts[0]} | {counts[1]} | {counts[2]} |")
    return result


if __name__ == "__main__":
    bank, limits = records()
    lines = report(bank, limits)
    print("50-step counts: normal /3000, rewrite /1000, joint & two oracle ceilings /500, full joint /500")
    print(*lines[:4], sep="\n")
    print("Imprint-F: source, unmarked target and modified target accepted /100")
    print(*lines[4:], sep="\n")
    print("Imprint-F with scalar calibration, per 100 pairs")
    print(*imprint_points(bank, limits, old_originals()), sep="\n")
    print("Correct IDs per 500: explicit verdicts, 50-step eligible, fixed, common and per-source ceilings")
    print(*attribution(bank, limits), sep="\n")
    print("Clean-only cutoff: old originals and control accepts, then new normal, rewrite and joint")
    print(*clean_policy(bank, old_originals()), sep="\n")
    print("Label-informed upper bounds at <=13/1000 rewrite accepts and zero control accepts")
    for method in METHODS:
        n, j = retention(bank, method, 13)
        print(f"{DISPLAY[method]}  {n}/3000 normal  {j}/500 joint")
