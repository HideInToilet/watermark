"""Tests for the descriptor-to-latent update with a fixed pilot and sign frame."""
import unittest

import numpy as np

from experiments.budget.profile import inputs
from pilotbind.channel import GAMMA, SIZE, WEIGHTS, half_normal
from pilotbind.lite.projection import OrthogonalSketch, parts


def vector(bundle):
    return np.concatenate([np.sqrt(WEIGHTS[k]) * x for k, x in parts(bundle)])


class BindingStabilityTests(unittest.TestCase):
    def test_clipped_magnitude_is_nondecreasing_and_nonexpansive(self):
        x = np.r_[np.linspace(-15, 15, 301), 16, 18, 20]
        step = np.diff(half_normal(x))
        self.assertGreaterEqual(step.min(), 0)
        # The rounded normal CDF loses relative precision near its upper limit.
        self.assertTrue(np.all(step <= np.diff(x) + 1e-4))

    def test_actual_nonlinear_embedding_update(self):
        for seed in range(7):
            key, ident, rng, source = inputs(seed)
            other = inputs(seed + 19)[-1]
            sketch = OrthogonalSketch(key.k_prng, ident)
            signs = key.encode_signs(ident, rng)[0]
            for subset in (tuple(WEIGHTS), *((k,) for k in WEIGHTS), ()):
                target = {k: other[k] if k in subset else v for k, v in source.items()}
                x, y = map(vector, (source, target))
                delta = sketch.rotation.apply(x - y)
                self.assertAlmostEqual(np.linalg.norm(x), 1.0)
                self.assertAlmostEqual(np.linalg.norm(y), 1.0)
                self.assertAlmostEqual(np.linalg.norm(delta) / np.sqrt(SIZE), np.linalg.norm(x - y))
                bound = np.linalg.norm(GAMMA * delta) / np.sqrt(SIZE)
                self.assertLessEqual(bound, .55 * np.linalg.norm(x - y) + 1e-12)
                v = sketch.embed(signs, source).astype(float) - sketch.embed(signs, target)
                self.assertLessEqual(np.linalg.norm(v) / np.sqrt(SIZE), bound + 1e-6)
                if not subset:
                    np.testing.assert_array_equal(v, 0.0)


if __name__ == "__main__":
    unittest.main()
