"""Exact empirical sensitivity to the scoring function and scalar cutoff.

The eight success bits are ordered as in assessment.NORMAL and assessment.EDITED.
An edited bit means a correct rejection. No generative model is used here.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from fractions import Fraction
from typing import NamedTuple

from experiments import assessment as audit

ORDINARY = (1 << len(audit.NORMAL)) - 1
ALL = (1 << (len(audit.NORMAL) + len(audit.EDITED))) - 1
REJECT = ALL ^ ORDINARY


class Line(NamedTuple):
    cutoff: float
    replacements: int
    zero: int
    one: int

    def at(self, credit: Fraction) -> Fraction:
        if not 0 <= credit <= 1:
            raise ValueError("Credit is outside [0,1]")
        return self.zero + (self.one - self.zero) * credit


def _max_pairing(credit: dict[int, int], debit: dict[int, int]) -> int:
    """Integral flow from positive patterns to their negative subpatterns."""
    source, target = -1, -2
    edges: dict[int, dict[int, int]] = defaultdict(dict)

    def link(i: int, j: int, capacity: int) -> None:
        edges[i][j] = capacity
        edges[j][i] = 0

    for j, count in debit.items():
        link(j, target, count)
    for i, count in credit.items():
        link(source, i, count)
        for j, need in debit.items():
            if (j & i) == j:
                link(i, j, min(count, need))
    total = 0
    while True:
        parent = {source: source}
        queue = deque([source])
        while queue and target not in parent:
            u = queue.popleft()
            for v, capacity in edges[u].items():
                if capacity and v not in parent:
                    parent[v] = u
                    queue.append(v)
        if target not in parent:
            return total
        path = []
        v = target
        while v != source:
            u = parent[v]
            path.append((u, v))
            v = u
        extra = min(edges[u][v] for u, v in path)
        for u, v in path:
            edges[u][v] -= extra
            edges[v][u] += extra
        total += extra


def _endpoint(diff: dict[int, int], both: bool) -> int:
    """Maximize the histogram difference on a normalized zero-credit lower set."""
    fixed = 0
    positive: dict[int, int] = {}
    negative: dict[int, int] = {}
    for v, count in diff.items():
        if v == ALL or not count:
            continue
        if v == 0 or (both and (not v & ORDINARY or not v & REJECT)):
            fixed += count
        elif count > 0:
            positive[v] = count
        else:
            negative[v] = -count
    return fixed + sum(positive.values()) - _max_pairing(positive, negative)


def endpoints(lite: Counter[int], reference: Counter[int]) -> tuple[int, int]:
    """Largest reference minus Lite credit with a cap of zero and of one."""
    for counts in (lite, reference):
        if not counts or any(
            type(v) is not int or not 0 <= v <= ALL
            or type(n) is not int or n < 0 for v, n in counts.items()
        ):
            raise ValueError("Invalid success histogram")
    if not lite.total() or lite.total() != reference.total():
        raise ValueError("Panels must have the same positive size")
    delta = {v: lite[v] - reference[v] for v in set(lite) | set(reference)}
    lo, hi = _endpoint(delta, True), _endpoint(delta, False)
    if lo > hi:
        raise ArithmeticError("Nested utility classes out of order")
    return lo, hi


def panel(bank: audit.Bank, method: str, cutoff: float) -> Counter[int]:
    """Count the success patterns at a transferred cutoff."""
    if not math.isfinite(cutoff):
        raise ValueError("Need a finite cutoff")
    return Counter(
        REJECT ^ sum(1 << j for j, t in enumerate((*audit.NORMAL, *audit.EDITED))
                     if bank[method, i, t].score50 >= cutoff)
        for i in range(500)
    )


def frontier(bank: audit.Bank, fixed: Counter[int], method: str) -> Iterator[Line]:
    """All distinct scalar decisions with no control accepts. Do not deploy these."""
    if method not in audit.METHODS or fixed.total() != 500:
        raise ValueError("Expected 500 sources and one known method")
    controls = [x.score50 for (m, _, t), x in bank.items()
                if m == method and (t.startswith("null_") or t == "wrong_key")]
    if len(controls) != 1500:
        raise ValueError("Incomplete control set")
    floor = max(controls)
    events: dict[float, list[tuple[int, int]]] = defaultdict(list)
    for i in range(500):
        for j, t in enumerate((*audit.NORMAL, *audit.EDITED)):
            value = bank[method, i, t].score50
            if value > floor:
                events[value].append((i, 1 << j))
    ceiling = max(events, default=floor)
    cutoff = math.nextafter(ceiling, math.inf) if math.isfinite(ceiling) else 0.0
    counts = Counter({REJECT: 500})
    states = [REJECT] * 500
    errors = 0
    if math.isfinite(cutoff):
        yield Line(cutoff, 0, *endpoints(fixed, counts))
    for value in sorted(events, reverse=True):
        # A threshold may never split a tie, even across query types.
        for i, bit in events[value]:
            counts[states[i]] -= 1
            states[i] ^= bit
            counts[states[i]] += 1
            errors += int(bool(bit & REJECT))
        yield Line(value, errors, *endpoints(fixed, counts))


def first_gain(lines: list[Line]) -> Fraction | None:
    """Infimum of caps permitting a strict gain. None means no gain is possible."""
    if not lines:
        raise ValueError("No feasible thresholds")
    if any(line.zero > 0 for line in lines):
        return Fraction(0)
    return min((Fraction(-line.zero, line.one - line.zero)
                for line in lines if line.one > 0), default=None)


def report(bank: audit.Bank, cutoffs: dict[str, float]) -> list[str]:
    fixed = panel(bank, audit.LITE, cutoffs[audit.LITE])
    rows = []
    for comp in audit.METHODS[1:]:
        lines = [s for s in frontier(bank, fixed, comp) if s.replacements <= 13]
        boundary = first_gain(lines)
        values = [max(s.at(q) for s in lines) for q in
                  (Fraction(0), Fraction(1, 2), Fraction(3, 4), Fraction(1))]
        cells = [audit.DISPLAY[comp], str(len(lines)), *(f"{float(v):g}" for v in values),
                 str(boundary) if boundary is not None else "—"]
        rows.append("| " + " | ".join(cells) + " |")
    return rows


if __name__ == "__main__":
    print("Maximum rival minus Lite points at four credit caps and the first-gain boundary")
    print(*report(*audit.records()), sep="\n")
