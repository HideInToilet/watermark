import unittest

import numpy as np

from experiments.template import MASKS, SIZE, alignment, half, predicted, sample, summarize
from pilotbind.channel import half_normal


class TestTemplateMoments(unittest.TestCase):
    def test_unclipped_quantile_and_quadrature(self):
        x = np.linspace(-4, 4, 21)
        np.testing.assert_allclose(half(x), half_normal(x), rtol=1e-10)
        self.assertTrue(np.isfinite(half(np.array([-25.0, 25.0]))).all())
        eps = 1 - 2 ** (-1 / 36)
        before = predicted(eps)
        after = predicted(eps, order=128)
        self.assertAlmostEqual(
            before["half_normal_cross_moment"], after["half_normal_cross_moment"], 12
        )
        for a, b in zip(before["windows"], after["windows"], strict=True):
            self.assertAlmostEqual(a["release_cross_moment"], b["release_cross_moment"], 12)
            self.assertAlmostEqual(a["cosine_mean"], 1.0 - eps)
        self.assertEqual(
            before["windows"][-1]["release_cross_moment"], before["windows"][-2]["release_cross_moment"]
        )

    def test_identity_for_fixed_clipped_energy_and_flips(self):
        rng = np.random.default_rng(7957)
        template = half_normal(rng.standard_normal(SIZE))
        flip = rng.random(SIZE) < 0.02
        flip[SIZE // 2 :] = False
        draft = template * (1 - 2.0 * flip)
        empirical = alignment(template, draft)
        for i, mask in enumerate(MASKS):
            expected = 1 - 2 * np.square(template[mask & flip]).sum() / np.square(template[mask]).sum()
            self.assertAlmostEqual(empirical[i], expected, 12)
        np.testing.assert_array_equal(alignment(template, template), np.ones(4))

    def test_population_variance_and_conditional_denominator(self):
        # For one Bernoulli flip and one owner coordinate, the first weight is Beta(1/2, 1/2).
        eps = 0.125
        exact = 4 * (eps * 3 / 8 - (eps / 2) ** 2)
        for window in predicted(eps)["windows"]:
            self.assertAlmostEqual(window["cosine_variance"] * (window["coordinates"] + 2) / 4, exact)
        block = sample((77, 2))
        stats = summarize([block])
        self.assertEqual(stats["independent_releases"], 2)
        self.assertEqual(stats["readouts"], 8)
        for row in stats["levels"].values():
            self.assertEqual(sum(row["outcomes"].values()), 2)
            self.assertEqual(
                row["recovered_cosine_mean"] is None, row["outcomes"].get("full_payload", 0) == 0
            )
        with self.assertRaises(ValueError):
            summarize([block, block])


if __name__ == "__main__":
    unittest.main()
