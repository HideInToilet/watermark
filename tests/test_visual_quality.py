import unittest

import numpy as np

from experiments.visual_quality.numerical import clip_delta, fid, kid, statistics


class VisualQuality(unittest.TestCase):
    def test_fid_matches_diagonal_gaussians(self):
        x = np.array([[-1, -2], [-1, 2], [1, -2], [1, 2]])
        y = x * [2, 0.5] + [5, 1]
        expected = 26 + 8 / 3
        self.assertAlmostEqual(fid(x, y), expected)
        self.assertAlmostEqual(fid(x, y, compact=True), expected)
        np.testing.assert_allclose(statistics(x)["sigma"], np.diag([4 / 3, 16 / 3]))

    def test_singular_and_mirrored_features(self):
        rng = np.random.default_rng(2)
        for n, d in [(3, 7), (90, 12), (16, 16)]:
            x = rng.standard_normal((n, d))
            y = rng.standard_normal((n, d))
            self.assertAlmostEqual(fid(x, x[::-1]), 0, places=6)
            self.assertAlmostEqual(fid(x, y), fid(y[::-1], x), places=7)
            self.assertAlmostEqual(fid(x, y, compact=True), fid(x, y, compact=False), places=6)
            self.assertAlmostEqual(fid(x, y), fid(x + 10, y + 10), places=7)

    def test_kid_excludes_only_same_sample_within_a_set(self):
        x = np.array([[0, 0], [1, 2], [3, 2], [1, 1], [0, 2]], float)
        y = x[::-1] * 0.7
        a = (x @ x.T / 2 + 1) ** 3
        b = (y @ y.T / 2 + 1) ** 3
        c = (x @ y.T / 2 + 1) ** 3
        ref = (a.sum() - a.trace() + b.sum() - b.trace()) / 20 - 2 * c.mean()
        self.assertAlmostEqual(kid(x, y, 2), ref)
        self.assertAlmostEqual(kid(x, y, 17), ref)

    def test_paired_clip_interval_and_sanity(self):
        out = clip_delta([0.2, 0.4, 0.6, 0.8], [0.1, 0.3, 0.5, 0.7], [0, 0, 1, 1])
        for key in ("delta", "lo", "hi"):
            self.assertAlmostEqual(out[key], 0.1)
        with self.assertRaises(ValueError):
            clip_delta([0.1, 9], [0, 0], [0, 1])
        for f in (fid, kid):
            with self.assertRaises(ValueError):
                f(np.zeros((2, 3)), np.zeros((4, 3)))
            with self.assertRaises(ValueError):
                f([[0, 0], [1, np.nan]], [[0, 0], [1, 2]])
