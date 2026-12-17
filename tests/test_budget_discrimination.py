"""Independently check score ties, incomplete panels and shared-key resampling."""

from __future__ import annotations

import unittest

import numpy as np

from experiments.budget.discrimination import area, ranked
from experiments.frontier.suite import BENIGN


def mann_whitney(x, y):
    return sum(int(a > b) + 0.5 * int(a == b) for a in x for b in y) / (len(x) * len(y))


class TestNative(unittest.TestCase):
    def test_ties_and_gates(self):
        x = np.array([3.0, 1.0, 1.0, -np.inf, 4.0])
        y = np.array([1.0, -np.inf, 5.0, 3.0, 3.0, 2.0])
        k = np.array([1, 0, 0, 1, 1])
        j = np.array([1, 0, 1, 1, 0, 1])
        w = np.array([[2, 0], [1, 1], [0, 2]])
        central, lo, hi = area(x, y, k, j, weights=w)
        self.assertAlmostEqual(central, mann_whitney(x, y))
        draws = [mann_whitney(np.repeat(x, row[k]), np.repeat(y, row[j])) for row in w]
        self.assertTrue(np.allclose((lo, hi), np.quantile(draws, [0.025, 0.975])))
        with self.assertRaises(ValueError):
            area(x, y, k, j + 1, weights=w)
        with self.assertRaises(ValueError):
            area(x, y * float("nan"), k, j, weights=w)

    def test_missing_frame_never_drops_an_observation(self):
        row = {"task": BENIGN[0], "raw": {"index_hat": None, "matches": 0}}
        for m in ("pilotbind", "pilotbind_2p", "tripwire_gspp", "gspp_s"):
            v, tag = ranked(m, row)
            self.assertTrue(np.isneginf(v))
            self.assertEqual(tag, "N")

    def test_no_information(self):
        zeros = np.zeros(4)
        w = [[1, 1]]
        self.assertEqual(area(zeros, zeros, [0, 0, 1, 1], [0, 0, 1, 1], weights=w), (0.5, 0.5, 0.5))


if __name__ == "__main__":
    unittest.main()
