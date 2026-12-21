"""Check the finite issuer bounds by constructing panels and removing each block."""
from fractions import Fraction
from itertools import product
import random
import unittest

from experiments.issuer_budget import Budget


def verify(rule, counts):
    source = rule.witness(counts)
    values = []
    rng = random.Random(1912)
    for i, holdout in enumerate(source):
        train = source[:i]+source[i+1:]
        rng.shuffle(train)
        theta = rule.witness_policy(train)
        if theta != i+1:
            raise AssertionError((rule, counts, theta))
        values.append(sum(not a < theta <= b for a, b in holdout))
    return tuple(values)


class IssuerRiskTests(unittest.TestCase):
    def test_clean_and_two_sided(self):
        clean = Budget(25, 20, 2, False)
        self.assertEqual(clean.expected_fraction(), Fraction(22, 520))
        self.assertEqual(clean.tail(1), Fraction(3, 26))
        self.assertEqual(clean.tail(3), Fraction(1, 26))
        self.assertEqual(Budget(25, 20, 0, True).expected_fraction(), Fraction(2, 26))
        self.assertEqual(Budget(25, 20, 14).expected_fraction(), Fraction(68, 520))

    def test_saturates(self):
        for sides in (True, False):
            for blocks in range(1, 5):
                rule = Budget(blocks, 3, 3*blocks, sides)
                self.assertEqual(rule.tail(3), 1)
                self.assertEqual(rule.expected_fraction(), 1)

    def test_witness_all_small_allocations(self):
        for sides in (True, False):
            for b, m in product(range(1, 5), range(1, 4)):
                for k in range(b*m+1):
                    rule = Budget(b, m, k, sides)
                    for counts in product(range(m+1), repeat=rule.inside):
                        if sum(counts) > rule.capacity:
                            continue
                        errors = verify(rule, counts)
                        desired = ((m,) if sides else ()) + counts + (m,)
                        self.assertEqual(errors, desired)

    def test_nonlinear_costs_and_directional_limits(self):
        for m, b in product(range(1, 5), range(1, 5)):
            for k in range(min(7, m*b+1)):
                for u, v in ((0, 0), (k, k), (k//2, k), (k, 0)):
                    rule = Budget(b, m, k, ordinary=u, replacements=v)
                    cost = [j**2 + 5*int(j > 1) for j in range(m+1)]
                    value, counts = rule.maximize(cost)
                    held = verify(rule, counts)
                    self.assertEqual(value, Fraction(sum(cost[t] for t in held), b+1))
                    brute = max(sum(cost[t] for t in a)
                                for a in product(range(m+1), repeat=rule.inside)
                                if sum(a) <= rule.capacity)
                    self.assertEqual(value, Fraction(brute+2*cost[m], b+1))

    def test_invalid(self):
        for args in [(0, 3, 1), (5, 0, 2), (1, 2, 3), (1, 2, -1), (2, 2, True),
                     (1, 1, 0, False, None, 1), (2, 3, None), (1, 1, 0, 1)]:
            with self.assertRaises(ValueError):
                Budget(*args)
        rule = Budget(2, 2, 1)
        self.assertIsNone(rule.witness_policy([]))
        for cost in ([-1, 0, 1], [0, 3, 2], [0, 1]):
            with self.assertRaises(ValueError):
                rule.maximize(cost)
        with self.assertRaises(ValueError):
            rule.tail(0)
        with self.assertRaises(ValueError):
            rule.witness([1, 1])


if __name__ == "__main__":
    unittest.main()
