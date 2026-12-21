"""Sensitivity of a joint benchmark to incomplete scalar verification scores.

Each source has two non-empty lists. Ordinary queries should be accepted and
replacements should be rejected. An absent score is denoted by None. A known
score s is accepted exactly when s >= t, with ONE cutoff t for all sources.

These are retrospective statements about a finite score table. The code has
no access to images, verifier parameters, prompts or secrets.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Iterable, Sequence


Row = tuple[Sequence[float | None], Sequence[float | None]]


@dataclass(frozen=True)
class Completion:
    """Optimal values for one specified treatment of missing observations."""

    sources: int
    observed: int
    missing_ordinary: int
    missing_replacements: int
    fixed_success: int
    best_success: int
    target: int
    changes_to_target: int
    changes_to_exceed: int | None
    changes_to_all: int
    cut_patterns: int


def _least_changes(histogram: list[int], k: int) -> int:
    total = 0
    for cost, count in enumerate(histogram):
        take = min(k, count)
        total += cost * take
        k -= take
        if k == 0:
            return total
    raise ValueError("Target exceeds number of sources")


def _number(x: Real) -> float:
    if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x):
        raise ValueError("Known scores and the cutoff must be finite real numbers")
    return float(x)


def audit(
    rows: Iterable[Row], cutoff: float, target: int, *, favorable: bool = True
) -> Completion:
    """Maximize joint successes and count the fewest query corrections for target.

    With favorable=True every absent entry gets full credit independently.
    With favorable=False absence always means rejection. An extra correction
    changes one remaining query verdict at unit cost at the selected threshold.
    The correction counts have separate optima at each target.

    Sorting the s finite observations costs O(s log s). Each tied group is
    applied together, using a histogram of per-source errors. With q queries
    per release the subsequent sweep takes O((s+1) q) time, O(s+n+q) space.
    """
    fixed = _number(cutoff)
    if isinstance(target, bool) or not isinstance(target, Integral):
        raise ValueError("Expected an integer target")
    if not isinstance(favorable, bool):
        raise ValueError("Expected an explicit missing-score convention")
    changes = defaultdict(list)
    costs = []
    absent_g = absent_r = known = width = locked = 0
    for i, (ordinary, replacements) in enumerate(rows):
        if not len(ordinary) or not len(replacements):
            raise ValueError("Both ordinary and replacement observations are required")
        width = max(width, len(ordinary) + len(replacements))
        initial = fixed_errors = 0
        for group, expected in ((ordinary, True), (replacements, False)):
            for cell in group:
                if cell is None:
                    absent_g += int(expected)
                    absent_r += int(not expected)
                    initial += int(expected and not favorable)
                    fixed_errors += int(expected and not favorable)
                else:
                    score = _number(cell)
                    known += 1
                    initial += int(not expected)
                    fixed_errors += int((score >= fixed) != expected)
                    changes[score].append((i, 1 if expected else -1))
        costs.append(initial)
        locked += int(fixed_errors == 0)
    n = len(costs)
    if not n or not 0 <= target <= n:
        raise ValueError("Target must lie between zero and the positive sample size")
    k = int(target)
    goals = {k, min(k + 1, n), n}
    histogram = [0] * (width + 1)
    for cost in costs:
        histogram[cost] += 1
    best = histogram[0]
    minima = {g: _least_changes(histogram, g) for g in goals}
    # Initially the cutoff is at or below all finite scores. Moving past
    # one value flips the whole tied group and gives the next attainable pattern.
    for value in sorted(changes):
        for idx, diff in changes[value]:
            histogram[costs[idx]] -= 1
            costs[idx] += diff
            histogram[costs[idx]] += 1
        best = max(best, histogram[0])
        for g in goals:
            minima[g] = min(minima[g], _least_changes(histogram, g))
    return Completion(
        n, known, absent_g, absent_r, locked, best, k, minima[k],
        minima.get(k + 1), minima[n], len(changes) + 1,
    )


def benchmark() -> tuple[Completion, Completion, Completion]:
    """Recount the 500 matched sources from the compact local score archive."""
    from experiments.assessment import NORMAL, EDITED, LITE, TW, records
    bank, limits = records()

    def get_rows(m: str):
        def values(i: int, tasks: Sequence[str]):
            scores = [bank[m, i, task].score50 for task in tasks]
            return [v if isfinite(v) else None for v in scores]
        return [(values(i, NORMAL), values(i, EDITED)) for i in range(500)]

    base = audit(get_rows(LITE), limits[LITE], 500, favorable=False)
    target = base.fixed_success
    rival = get_rows(TW)
    return (base, audit(rival, limits[TW], target, favorable=False),
            audit(rival, limits[TW], target, favorable=True))


if __name__ == "__main__":
    lite, actual, ideal = benchmark()
    print(f"Lite 统一阈值下 {lite.fixed_success}/{lite.sources} 个来源联合成功。")
    print(f"Tripwire 单编码器固定阈值下 {actual.fixed_success}，事后最优 {actual.best_success}。")
    print(f"普通查询缺分 {ideal.missing_ordinary} 次，改写查询缺分 {ideal.missing_replacements} 次。")
    print(f"全部缺分判对后，固定阈值下 {ideal.fixed_success}，事后最优 {ideal.best_success}。")
    print(f"追平 Lite 至少还需纠正 {ideal.changes_to_target} 次已有分数的判定。")
