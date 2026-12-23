"""Independent finite checks for the common scoring-function envelope."""
import itertools
import random
import unittest
from collections import Counter
from fractions import Fraction

from experiments import assessment as a
from experiments import credit as c


class CreditTests(unittest.TestCase):
    def test_every_three_bit_monotone_rule_with_one_third_partial_credit(self):
        # Expand three ordered bits into the eight-condition domain.
        def expand(x):
            return (x & 1) | (62 if x & 2 else 0) | (192 if x & 4 else 0)

        rules = []
        for mid in itertools.product((0, 1, 3), repeat=6):
            u = (0, *mid, 3)
            if any(u[i] > 1 for i in (1, 2, 3, 4)):
                continue
            if all(u[i] <= u[j] for i in range(8) for j in range(8) if i & j == i):
                rules.append(u)
        rng = random.Random(70919)
        for _ in range(240):
            x = rng.choices(range(8), k=28)
            y = rng.choices(range(8), k=28)
            target = max(sum(u[j] - u[i] for i, j in zip(x, y, strict=True)) for u in rules)
            low, high = c.endpoints(Counter(map(expand, x)), Counter(map(expand, y)))
            self.assertEqual(2 * low + high, target)

    def test_rerouting_may_be_needed(self):
        # The restrictive pattern can pay for only the first debit.
        self.assertEqual(c._max_pairing({7: 2, 1: 2}, {1: 2, 2: 2}), 4)
        self.assertEqual(c._max_pairing({5: 2, 1: 1}, {1: 1, 2: 3}), 1)

    def test_normalized_endpoints(self):
        self.assertEqual(c.endpoints(Counter({255: 4}), Counter({0: 4})), (-4, -4))
        self.assertEqual(c.endpoints(Counter({63: 9}), Counter({192: 9})), (0, 9))
        self.assertEqual(c.endpoints(Counter(range(256)), Counter(range(256))), (0, 0))
        for bad in ({}, {0: 0}, {0: 1, 5: -2}, {256: 1}, {True: 4}, {1: 1.5}):
            with self.assertRaises(ValueError):
                c.endpoints(Counter(bad), Counter(bad))
        with self.assertRaises(ValueError):
            c.endpoints(Counter({0: 4}), Counter({255: 3}))

    def test_gain_boundary(self):
        lines = [c.Line(4, 1, -11, 4), c.Line(3, 2, -9, 3)]
        self.assertEqual(c.first_gain(lines), Fraction(11, 15))
        self.assertEqual(max(x.at(Fraction(11, 15)) for x in lines), 0)
        self.assertEqual(c.first_gain([c.Line(2, 3, 1, 3)]), 0)
        self.assertIsNone(c.first_gain([c.Line(2, 3, -1, 0)]))
        with self.assertRaises(ValueError):
            c.first_gain([])
        with self.assertRaises(ValueError):
            lines[0].at(Fraction(3, 2))

    def test_joint_ties_and_failed_checks(self):
        bank, limits = a.records()
        fixed = c.panel(bank, a.LITE, limits[a.LITE])
        for k in list(bank):
            if k[0] != a.TW:
                continue
            task = k[2]
            value = (float("-inf") if k[1] % 4 == 0 else float(k[1] % 5)) if (
                task in a.EDITED + a.NORMAL) else 1.
            bank[k] = a.Score("N", value)
        lines = list(c.frontier(bank, fixed, a.TW))
        self.assertEqual([q.cutoff for q in lines[1:]], [4., 3., 2.])
        self.assertEqual(lines[0].replacements, 0)
        for line in lines:
            other = c.panel(bank, a.TW, line.cutoff)
            self.assertEqual(c.endpoints(fixed, other), (line.zero, line.one))
            self.assertEqual(sum((2 - (v >> 6).bit_count()) * n for v, n in other.items()),
                             line.replacements)

    def test_replay(self):
        bank, cut = a.records()
        rows = c.report(bank, cut)
        doc = (a.ROOT / "docs" / "assessment.md").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(rows), 3)
        for line in rows:
            self.assertEqual(doc.count(line), 1)
        fixed = c.panel(bank, a.LITE, cut[a.LITE])
        self.assertEqual(fixed[c.ALL], 490)
        f = list(c.frontier(bank, fixed, a.TW))
        self.assertEqual(len(f), 2695)
        self.assertEqual(c.first_gain(f), Fraction(11, 15))
        self.assertEqual(max(t.at(Fraction(1, 2)) for t in f), -3)


if __name__ == "__main__":
    unittest.main()
