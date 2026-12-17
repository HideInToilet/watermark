"""Dense reference checks for the fast structured implementation and v2 isolation."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.fft import dct

from experiments.budget.profile import agreement, inputs, profile
from experiments.frontier.suite import fingerprint
from pilotbind.channel import SIZE, WEIGHTS, Sketch
from pilotbind.lite.projection import OrthogonalSketch, Rotation


def explicit(rotation):
    # Reference only. Construct the full operator, including each signed permutation.
    n = len(rotation.indices)
    c = dct(np.eye(n), norm="ortho", axis=0)
    perm = np.eye(n)[:, rotation.indices]
    return np.sqrt(n) * np.diag(rotation.last) @ c @ np.diag(rotation.middle) @ c @ perm


class TestRotation(unittest.TestCase):
    def test_cold_pairing(self):
        a = {"input_sha": "a", "output_sha": "b", "seed": 0, "scores": {"sscd": 1.0}}
        b = {**a, "scores": {"sscd": 1.0 + 1e-13}}
        dense = {**a, "output_sha": "c"}
        sample = {"structured": a, "adjoint": b, "dense": dense}
        self.assertLess(agreement(sample), 5e-12)
        for bad in ({"seed": 2}, {"input_sha": "b"}, {"output_sha": "c"}, {"scores": {"sscd": 1.001}}):
            with self.assertRaises(ValueError):
                agreement({**sample, "adjoint": {**b, **bad}})
        with self.assertRaises(ValueError):
            profile("all", 2)

    def test_full_operator_float64(self):
        for size in (64, 128, 512):
            x = np.random.default_rng(size).standard_normal((5, size))
            op = Rotation(bytes(32), 35246, size)
            matrix = explicit(op)
            np.testing.assert_allclose(op.apply(x), x @ matrix.T, rtol=2e-12, atol=2e-12)
            np.testing.assert_allclose(op.adjoint(x), x @ matrix, rtol=2e-12, atol=2e-12)
            np.testing.assert_allclose(op.adjoint(op.apply(x)) / size, x, rtol=2e-12, atol=2e-12)

    def test_actual_dimensions(self):
        key, i, rng, f = inputs(5712)
        s = OrthogonalSketch(key.k_prng, i)
        signs = key.encode_signs(i, rng)[0]
        q = Sketch(key.k_prng, i)
        np.testing.assert_array_equal(q.draft(signs), s.draft(signs))
        channels, cells, total = s._project(f, WEIGHTS)
        projection = np.stack(list(channels.values()))
        np.testing.assert_allclose(projection @ projection.T / SIZE, np.eye(4), atol=2e-12)
        self.assertEqual(len(cells), 16)
        np.testing.assert_allclose(np.sum(cells, axis=0) / 4, channels["local_grid"], atol=2e-12)
        np.testing.assert_allclose(total @ total / SIZE, 1, atol=2e-12)
        u = OrthogonalSketch(key.k_prng, i + 1)
        self.assertFalse(np.array_equal(s.embed(signs, f), u.embed(signs, f)))
        with patch.object(Sketch, "_matrix", side_effect=AssertionError("dense generation")):
            a = s.embed(signs, f)
            b = OrthogonalSketch(key.k_prng, i).embed(signs, f)
        np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            s.embed(signs, dict(f, local_grid=np.zeros((15, 128))))
        self.assertEqual(
            fingerprint("test"), "a6faf62de80f918e5b511c2b2e47af88efb5df7c38db07eb30dc00d7a8080ac1"
        )

    def test_precomputed_application(self):
        key, i, rng, f = inputs(5712)
        s = OrthogonalSketch(key.k_prng, i)
        signs = key.encode_signs(i, rng)[0]
        # Test the direct embed against the inherited summation of separate channels.
        np.testing.assert_array_equal(s.embed(signs, f), Sketch.embed(s, signs, f))


if __name__ == "__main__":
    unittest.main()
