"""Independent finite checks of the post-selection bounds."""
from fractions import Fraction
from itertools import chain
import unittest
from experiments.issuer_budget import Budget
from experiments.reader_menu import ReaderMenu


class MenuTests(unittest.TestCase):
    def test_inseparable_spare_capacities(self):
        rule = Budget(2, 3, 1, two_sided=False)
        m = ReaderMenu(rule, 2)
        self.assertEqual(m.expected_fraction(), Fraction(7, 9))
        self.assertLess(m.expected_fraction(), 2*rule.expected_fraction())
        self.assertEqual(m.tail(2), Fraction(2, 3))
        self.assertEqual(m.maximize([0, 1, 2, 3])[0], Fraction(7, 3))

    def test_invalid(self):
        p = Budget(2, 2, 1)
        for r in (0, -1, 1.5, False):
            with self.assertRaises(ValueError):
                ReaderMenu(p, r)
        m = ReaderMenu(p, 2)
        for costs in ((1, 2, 3), (0, 4, 3), (0, 2)):
            with self.assertRaises(ValueError):
                m.maximize(costs)
        for parts in [((2, 2),), ((2,), (1, 2)), ((2,), (2,), (2,))]:
            with self.assertRaises(ValueError):
                m.witness(parts)

    def test_held_out_constructive_profiles(self):
        for p in (Budget(1, 2, 0), Budget(4, 2, 3), Budget(6, 3, 2, False),
                  Budget(9, 4, 6, ordinary=1, replacements=3)):
            for r in (1, 2, 4, 9):
                m = ReaderMenu(p, r)
                n = p.blocks+1
                for kind in ("mean", "tail", "concave"):
                    g = [Fraction(i, p.size) if kind == "mean" else
                         int(i >= 2) if kind == "tail" else i*(2*p.size-i)
                         for i in range(p.size+1)]
                    value, parts = m.maximize(g)
                    if kind == "mean":
                        self.assertEqual(m.expected_fraction(), value)
                    elif kind == "tail":
                        self.assertEqual(m.tail(2), value)
                    if r == 1:
                        self.assertEqual(p.maximize(g)[0], value)
                    plan, data = m.witness(parts)
                    costs = []
                    for j, h in enumerate(chain.from_iterable(parts)):
                        cal = data[:j]+data[j+1:]
                        k, t = m.witness_choice(plan, cal[::-1])
                        self.assertEqual((k, t), (plan[j], j+1))
                        miss = sum(not a < t <= b for a, b in data[j][k])
                        self.assertEqual(miss, h)
                        losses = [q for z in cal for q in z[k]]
                        self.assertLessEqual(sum(t <= a or t > b for a,b in losses), p.errors)
                        self.assertLessEqual(sum(t <= a for a,b in losses), p.lower)
                        self.assertLessEqual(sum(t > b for a,b in losses), p.upper)
                        costs.append(g[miss])
                    self.assertEqual(Fraction(sum(costs), n), value)
