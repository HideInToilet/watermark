"""Risk of selecting a fixed reader and threshold on the same issuer blocks.

A choice can depend on every calibration observation across the finite menu.
An issuer has the same identity in every column. A block that is not deployed
has zero loss. All results are marginal and allow arbitrary dependence across
the readers' columns.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import inf
from typing import Sequence

try:
    from .issuer_budget import Budget
except ImportError:
    from issuer_budget import Budget


@dataclass(frozen=True)
class ReaderMenu:
    policy: Budget
    readers: int

    def __post_init__(self):
        if not isinstance(self.policy, Budget) or type(self.readers) is not int or self.readers < 1:
            raise ValueError("A fixed budget and a positive number of readers are required")

    def expected_fraction(self) -> Fraction:
        """Sharp bound with pooled errors and optional caps in each direction."""
        p = self.policy
        n = p.blocks + 1
        whole, part = divmod(p.lower + p.upper, p.size)
        full = min(n, self.readers * (p.extremes + whole))
        extra = min(n - full, self.readers)
        return Fraction(full*p.size + extra*part, n*p.size)

    def tail(self, at_least: int) -> Fraction:
        """The exact worst-case tail is the capped sum of individual bounds."""
        return min(Fraction(1), self.readers*self.policy.tail(at_least))

    def maximize(self, values: Sequence[int | Fraction]):
        """Maximize any increasing separable cost over groups of fit indices.

        Return the exact expectation and one list of failure counts per used
        reader. Label the groups in this order when constructing a witness.
        """
        p = self.policy
        g = tuple(map(Fraction, values))
        if len(g) != p.size + 1 or g[0] != 0 or any(a > b for a, b in zip(g, g[1:])):
            raise ValueError("Use increasing costs on 0..size with g(0)=0")
        n = p.blocks + 1
        # The best value for an allocated set of i held-out positions.
        best = [(i*g[-1], (p.size,)*i) for i in range(p.extremes + 1)]
        remaining = {0: (Fraction(), ())}
        for _ in range(p.extremes + 1, n + 1):
            nxt = {}
            for spent, (cost, path) in remaining.items():
                for h in range(min(p.size, p.capacity - spent) + 1):
                    v = (cost + g[h], path + (h,))
                    if spent+h not in nxt or nxt[spent+h] < v:
                        nxt[spent+h] = v
            remaining = nxt
            value, path = max(remaining.values())
            counts = (p.size,)*int(p.two_sided) + path + (p.size,)
            best.append((p.extremes*g[-1] + value, counts))
        # Consider all assignments of held-out blocks to at most R readers.
        choices = {0: (Fraction(), ())}
        for _ in range(min(n, self.readers)):
            nxt = {}
            for used, (cost, paths) in choices.items():
                for k in range(n-used + 1):
                    gain, path = best[k]
                    v = (cost+gain, paths+((path,) if k else ()))
                    if used+k not in nxt or nxt[used+k] < v:
                        nxt[used+k] = v
            choices = nxt
        cost, parts = choices[n]
        return cost/n, parts

    def witness(self, parts):
        """Build fixed score columns from an allocation returned by maximize.

        The construction uses one column per used reader. Unused readers can
        duplicate any column. No test block is revealed to the policy.
        """
        p = self.policy
        n = p.blocks + 1
        if (not 1 <= len(parts) <= self.readers or sum(map(len, parts)) != n or
                any(not path for path in parts)):
            raise ValueError("Invalid partition")
        records = [[] for _ in range(n)]
        assignment = []
        for k, path in enumerate(parts):
            i = len(assignment)
            assignment.extend([k]*len(path))
            lower = p.lower
            middle = path[int(p.two_sided):-1]
            if (path[-1] != p.size or (p.two_sided and path[0] != p.size)
                    or sum(middle) > p.capacity
                    or any(type(h) is not int or not 0 <= h <= p.size for h in path)):
                raise ValueError("Invalid count profile")
            for j in range(1, n+1):
                lo, hi = -j if p.two_sided else -inf, n+j
                down = up = 0
                x = j-i-1
                if 0 <= x < len(path):
                    if x == len(path)-1:
                        up = p.size
                    elif x == 0 and p.two_sided:
                        down = p.size
                    else:
                        down = min(path[x], lower)
                        lower -= down
                        up = path[x]-down
                intervals = ((j, hi),)*down + ((lo, j-.5),)*up + ((lo, hi),)*(p.size-down-up)
                records[j-1].append(intervals)
        return tuple(assignment), tuple(tuple(t) for t in records)

    def witness_choice(self, assignment, calibration):
        """Choose the witness reader and cutoff using the calibration multiset."""
        n = self.policy.blocks+1
        if len(assignment) != n or len(calibration) != n-1:
            return None
        missing = set(range(1, n+1))
        for block in calibration:
            if not block or not block[0]:
                return None
            a, b = block[0][0]
            code = b-n if b > n else (-a if self.policy.two_sided else b+.5)
            if code not in missing:
                return None
            missing.remove(code)
        j = next(iter(missing))
        k = assignment[j-1]
        if (type(k) is not int or not 0 <= k < self.readers
                or any(k >= len(record) for record in calibration)):
            return None
        column = [record[k] for record in calibration]
        if self.policy.witness_policy(column) != j:
            return None
        return k, j
