"""Two identical previews precede the development-only decision to request one more."""

import unittest
from collections import Counter

import numpy as np

from experiments.budget import conditional as cond
from experiments.budget.profile import inputs as fixed
from pilotbind.lite.codec import issue


class PreviewProbe:
    def __init__(self, features):
        self.views = features
        self.stage = 0
        self.calls = []

    def preview(self, prompts, latents, *, steps, order):
        self.calls.append((tuple(prompts), steps, order))
        self.stage += 1
        return prompts

    def features(self, images):
        return [self.views[self.stage - 1][p] for p in images]

    def generate(self, prompts, z):
        return z


class TestConditional(unittest.TestCase):
    def setUp(self):
        self.key, _, _, a = fixed(1)
        _, _, _, b = fixed(2)
        _, _, _, c = fixed(3)
        self.views = [{"a": a, "b": a}, {"a": a, "b": b}, {"a": b, "b": c}]
        self.labels = ["a", "b"]
        self.ids = [3, 7]

    def test_unmodified_branches(self):
        def seeds():
            return [np.random.default_rng(n) for n in self.ids]

        short = issue(PreviewProbe(self.views), self.key, self.labels, self.ids, seeds(), cond.SHORT)
        full = issue(PreviewProbe(self.views), self.key, self.labels, self.ids, seeds(), cond.BASE)
        b = PreviewProbe(self.views)
        values, stability = cond.generate(b, self.key, self.labels, self.ids, seeds(), 0.5)
        self.assertAlmostEqual(stability[0], 1.0)
        self.assertLess(stability[1], 0.5)
        np.testing.assert_array_equal(values[0], short[0])
        np.testing.assert_array_equal(values[1], full[1])
        self.assertFalse(np.array_equal(values[0], full[0]))
        self.assertFalse(np.array_equal(values[1], short[1]))
        self.assertEqual(b.calls, [(("a", "b"), 8, 1), (("a", "b"), 10, 1), (("b",), 14, 1)])
        probe = PreviewProbe(self.views)
        no_image, estimates = cond.generate(probe, self.key, self.labels, self.ids, seeds(), None)
        self.assertIsNone(no_image)
        self.assertEqual(estimates, stability)
        self.assertEqual(len(probe.calls), 2)
        self.assertEqual(cond.SHORT.steps, 68)
        self.assertEqual(cond.BASE.steps, 82)

    def test_balanced_descriptive_study(self):
        self.assertEqual(len(set(cond.ORDER)), 6)
        for j in range(3):
            counts = Counter(cond.ORDER[i % len(cond.ORDER)][j] for i in range(20))
            self.assertEqual(sorted(counts.values()), [6, 7, 7])
        with self.assertRaises(ValueError):
            cond.calibrate(cond.public()["test"], None)
        with self.assertRaises(ValueError):
            cond.variant("pilotbind_lite")


if __name__ == "__main__":
    unittest.main()
