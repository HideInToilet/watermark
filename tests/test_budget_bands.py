"""Equivalence at the original spectrum and coverage of the protected core."""

from __future__ import annotations

import unittest
from unittest.mock import Mock

import numpy as np

from experiments.budget import allocation as a
from experiments.budget.profile import inputs
from pilotbind.carrier import latent_to_dct
from pilotbind.channel import RADIUS, SIZE, WEIGHTS
from pilotbind.lite import codec, subbands
from pilotbind.lite.projection import OrthogonalSketch
from pilotbind.recovery.multitime import equalize


class TestSubbands(unittest.TestCase):
    def test_constrained_band_allocation(self):
        q = np.array(a.CORRELATION2)
        t = a.allocate(q)
        baseline = np.square(np.asarray(a.BASE) * a.SHORT.strength)
        np.testing.assert_array_equal(a.COUNTS, [808, 3288, 8228, 2984])
        self.assertAlmostEqual(a.cost(t), a.cost(baseline), places=6)
        self.assertEqual(tuple(np.round(np.sqrt(t), 3)), a.ALLOCATED.levels)
        self.assertGreater(a.objective(t, q), a.objective(baseline, q))
        rates = a.marginal(t, q)
        self.assertEqual(t[0], a.LOW)
        self.assertLess(rates[0], rates[1])
        np.testing.assert_allclose(rates[1:], rates[1], atol=1e-8)
        with self.assertRaises(ValueError):
            a.allocate((0, 1, 1, 1))

    def test_equivalent_uniform_schedule(self):
        standard = subbands.Spectrum(12, (0.30, 0.45, 0.55, 0.55))
        for seed, strength in enumerate((0.7, 0.85, 1.0, 1.1)):
            key, i, rng, data = inputs(seed + 67)
            signs = key.encode_signs(i, rng)[0]
            sketch = OrthogonalSketch(key.k_prng, i)
            expected = codec.embed(sketch, signs, data, strength)
            got = subbands.embed(sketch, signs, data, strength, standard)
            np.testing.assert_array_equal(expected, got)
            z = latent_to_dct(got).reshape(4, 4096)
            x = z + rng.standard_normal((5, 4, 4096))
            fused = equalize(x, sketch.reference(signs))
            original = codec.scores(fused, sketch, signs, data, strength)
            current = subbands.scores(fused, sketch, signs, data, strength, standard)
            self.assertEqual(original, current)

    def test_layout_and_matched_estimate(self):
        key, i, rng, data = inputs(198)
        signs = key.encode_signs(i, rng)[0]
        sketch = OrthogonalSketch(key.k_prng, i)
        plan = subbands.Spectrum(18, (0.23, 0.38, 0.48, 0.5))
        draft = latent_to_dct(sketch.draft(signs))
        w = latent_to_dct(subbands.embed(sketch, signs, data, 1.0, plan))
        mask = RADIUS < 18
        self.assertEqual(int(mask.sum()), 1076)
        np.testing.assert_allclose(w[mask], draft[mask], atol=2.5e-7, rtol=0)
        self.assertTrue(np.all(np.sign(w) == signs))
        self.assertGreater(np.linalg.norm(w - draft), 5)
        score = subbands.scores(w, sketch, signs, data, 1.0, plan)
        self.assertGreater(score["precision"], 10)
        self.assertGreater(min(score[k] for k in WEIGHTS), 0.80)
        with self.assertRaises(ValueError):
            subbands.scores(w[: SIZE - 1], sketch, signs, data, 1.0, plan)

    def test_single_release_same_random_stream(self):
        key, i, _, data = inputs(32)
        b = Mock()
        b.preview.side_effect = lambda p, z, **kwargs: list(z)
        b.generate.side_effect = lambda p, z: list(z)
        b.features.side_effect = lambda imgs: [data for _ in imgs]
        recipe = codec.Recipe((8, 12), (1.0, 0.85), 0.85, 2)
        standard = subbands.Spectrum(12, (0.30, 0.45, 0.55, 0.55))
        first = codec.issue(b, key, ["scene"], [i], [np.random.default_rng(21)], recipe)
        b.reset_mock()
        other = subbands.issue(b, key, ["scene"], [i], [np.random.default_rng(21)], recipe, standard)
        self.assertEqual(b.preview.call_count, 2)
        self.assertEqual([c.kwargs["steps"] for c in b.preview.call_args_list], [8, 12])
        b.generate.assert_called_once()
        b.verification_path.assert_not_called()
        np.testing.assert_array_equal(first, other)

    def test_invalid_allocations(self):
        for k, v in [
            (24, (0.2, 0.4, 0.44, 0.5)),
            (18, (0.2, 0.4, 0.44)),
            (18, (0.2, np.nan, 0.44, 0.5)),
            (18, (0.2, 0.8, 0.44, 0.5)),
        ]:
            with self.assertRaises(ValueError):
                subbands.Spectrum(k, v)


if __name__ == "__main__":
    unittest.main()
