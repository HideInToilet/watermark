"""Finite-sample bounds for threshold calibration across exchangeable issuer blocks.

A source succeeds on an interval (a, b] or on the lower ray (-inf, b].
The solver may abstain. An abstention incurs zero *deployment* loss here.
The guarantee is marginal over calibration and the new block, and requires
a fixed measurement rule. No independence within an issuer is needed.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import inf
from typing import Sequence


@dataclass(frozen=True)
class Budget:
    """Permitted pooled counts on all calibration blocks, excluding the test issuer.

    For ordinary-only calibration use two_sided=False. Otherwise a failure is
    the union of the two events score_loss and accepted_replacement. Optional
    component budgets can further restrict the calibration policy.
    """

    blocks: int
    size: int
    errors: int
    two_sided: bool = True
    ordinary: int | None = None
    replacements: int | None = None

    def __post_init__(self):
        if type(self.blocks) is not int or self.blocks < 1:
            raise ValueError("Need at least one calibration block")
        if type(self.size) is not int or self.size < 1:
            raise ValueError("Need positive, equal block size")
        if type(self.two_sided) is not bool:
            raise ValueError("two_sided must be Boolean")
        if type(self.errors) is not int:
            raise ValueError("An integer error budget is required")
        for v in (self.errors, self.ordinary, self.replacements):
            if v is not None and (type(v) is not int or not 0 <= v <= self.blocks*self.size):
                raise ValueError("Invalid calibration count")
        if not self.two_sided and self.replacements not in (None, 0):
            raise ValueError("A one-sided problem has no replacement budget")

    @property
    def extremes(self) -> int:
        return 2 if self.two_sided else 1

    @property
    def upper(self) -> int:
        """Losses persistent toward higher cutoffs."""
        return self.errors if self.ordinary is None else min(self.errors, self.ordinary)

    @property
    def lower(self) -> int:
        """Losses persistent toward lower cutoffs."""
        if not self.two_sided:
            return 0
        return self.errors if self.replacements is None else min(self.errors, self.replacements)

    @property
    def inside(self) -> int:
        return self.blocks + 1 - self.extremes

    @property
    def capacity(self) -> int:
        return min(self.upper + self.lower, self.inside * self.size)

    def expected_fraction(self) -> Fraction:
        """Sharp upper bound on E[1{deploy} H / size] over the stated policy class."""
        return Fraction(self.extremes*self.size + self.capacity, (self.blocks+1)*self.size)

    def tail(self, at_least: int) -> Fraction:
        """Sharp upper bound on P(deploy and H >= at_least)."""
        if type(at_least) is not int or not 1 <= at_least <= self.size:
            raise ValueError("Use a count between 1 and the block size")
        count = self.extremes + min(self.inside, self.capacity // at_least)
        return Fraction(count, self.blocks+1)

    def maximize(self, values: Sequence[int | Fraction]) -> tuple[Fraction, tuple[int, ...]]:
        """Optimize a nonnegative nondecreasing cost g(0),...,g(size) exactly.

        Return an attainable expected deployment cost and an extremal interior
        allocation. The values are converted to exact fractions.
        """
        g = tuple(map(Fraction, values))
        if len(g) != self.size+1 or g[0] != 0 or any(a > b for a, b in zip(g, g[1:])):
            raise ValueError("Use a nondecreasing cost on 0..size with g(0)=0")
        remaining = {0: (Fraction(), ())}
        for _ in range(self.inside):
            extended = {}
            for spent, (value, allocation) in remaining.items():
                for count in range(1 + min(self.size, self.capacity - spent)):
                    key = spent+count
                    choice = value+g[count], allocation+(count,)
                    if key not in extended or extended[key] < choice:
                        extended[key] = choice
            remaining = extended
        cost, counts = max(remaining.values())
        return (cost+self.extremes*g[-1])/(self.blocks+1), counts

    def witness(self, counts: Sequence[int]) -> list[list[tuple[float, float]]]:
        """Construct ordered source intervals attaining the requested profile.

        All intervals from each block carry its ordinal in a nonbinding
        upper or lower endpoint. Thus a symmetric policy can identify the
        missing ordinal from the calibration blocks, choose that cutoff
        when feasible, and otherwise decline. This is a mathematical witness,
        not a proposed rule for selecting a threshold on real images.
        """
        if (len(counts) != self.inside or sum(counts) > self.capacity or
                any(type(c) is not int or not 0 <= c <= self.size for c in counts)):
            raise ValueError("Invalid interior allocation")
        blocks = []
        left = self.lower
        n = self.blocks + 1
        for j in range(1, n+1):
            if self.two_sided and j == 1:
                down, up = self.size, 0
            elif j == n:
                down, up = 0, self.size
            else:
                count = counts[j-1-int(self.two_sided)]
                down = min(left, count)
                up = count-down
                left -= down
            lo, hi = -j if self.two_sided else -inf, n+j
            blocks.append([(j, hi)] * down + [(lo, j-.5)] * up +
                          [(lo, hi)] * (self.size - down - up))
        return blocks

    def witness_policy(self, calibration: Sequence[Sequence[tuple[float, float]]]) -> int | None:
        """Recover one witness cutoff from an unordered multiset of blocks."""
        if len(calibration) != self.blocks or any(len(group) != self.size for group in calibration):
            return None
        n = self.blocks+1
        ordinals = set(range(1, n+1))
        for group in calibration:
            keys = set()
            for a, b in group:
                if b > n:
                    keys.add(b-n)
                elif self.two_sided:
                    keys.add(-a)
                else:
                    keys.add(b+.5)
            if len(keys) != 1 or not keys <= ordinals:
                return None
            ordinals.difference_update(keys)
        if len(ordinals) != 1:
            return None
        cut = int(next(iter(ordinals)))
        total = lower = upper = 0
        for group in calibration:
            for a, b in group:
                lower += cut <= a
                upper += cut > b
                total += cut <= a or cut > b
        if total > self.errors or lower > self.lower or upper > self.upper:
            return None
        return cut
