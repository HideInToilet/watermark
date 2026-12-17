"""No cross-panel fitting or changes to the deployed decision rule."""

from __future__ import annotations

import unittest
from collections import Counter

import numpy as np

from experiments.budget import ablation as a
from experiments.frontier.suite import ATTACKS, BENIGN, QUERY
from pilotbind.lite.response import LinearResponse


class TestAblation(unittest.TestCase):
    def test_histories_are_separate(self):
        left, right = [a.sample(h) for h in a.HISTORY]
        self.assertEqual((len(left), len(right)), (4000, 4000))
        self.assertEqual(set(left) & set(right), set())
        self.assertEqual(set(left) | set(right), set(a.sample("both")))
        for attack in ATTACKS:
            indices = a.sample(attack)
            tags = Counter(QUERY[i % len(QUERY)] for i in indices)
            self.assertEqual(set(tags), set(BENIGN) | {attack})
            self.assertEqual(len(set(indices)), 7000)
            self.assertEqual(tags[attack], 2000)
            self.assertEqual(sum(tags.values()), 8000)
        with self.assertRaises(ValueError):
            a.sample("test")

    def test_content_and_channel(self):
        x = np.ones((3, 44))
        x[:, 0:4] = np.array([[0.2], [0.6], [0.9]])
        ok = np.array([True, True, False])
        model = LinearResponse((0.0,) * 44, 0.5, "1" * 64)
        rules = {r.name: r for r in a.RULES}
        fitted = {name: (model, 1) for name in rules}
        for rule in ("content57", "registered", "linear_content"):
            v = a.decisions(rules[rule], fitted, (x, ok, []))
            self.assertEqual(v.tolist(), [False, True, False])
        for rule in ("without_floor", "linear_channel", "pilot_gate"):
            v = a.decisions(rules[rule], fitted, (x, ok, []))
            self.assertEqual(v.tolist(), [True, True, False])
        self.assertTrue((a.mask(x, a.CONTENT)[:, 4:] == 0).all())
        self.assertTrue((a.mask(x, a.POWER)[:, :24] == 0).all())
        self.assertTrue(np.array_equal(a.mask(x, a.ALL), x))

    def test_same_primary_unit(self):
        signed = np.zeros((3, 9), bool)
        signed[:, :6] = True
        signed[0, 6:8] = True
        signed[1, 1] = False
        signed[2, 8] = True
        report = a.summarize(signed.ravel(), np.array([True, False]))
        self.assertEqual(report["all_safe"], 1)
        self.assertEqual(report["edits"], 14)
        self.assertEqual(report["rewrites"], 2)
        self.assertEqual(report["wrong_key"], 1)
        self.assertEqual(report["unmarked"], 1)


if __name__ == "__main__":
    unittest.main()
