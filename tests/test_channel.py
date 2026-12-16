import hashlib
import math
import unittest

import numpy as np

from pilotbind.carrier import (
    _pack_gf2_matrix,
    dct_to_latent,
    gf2_row_reduce_and_solve_packed,
    latent_to_dct,
)
from pilotbind.channel import GAMMA, RADIUS, SIZE, WEIGHTS, Sketch
from pilotbind.descriptors import drift, luminance, unit, visual_bundle


def features(cosine=1.0):
    x = np.array([cosine, math.sqrt(1.0 - cosine**2)])
    return {k: np.tile(x, (16, 1)) if k == "local_grid" else x.copy() for k in WEIGHTS}


class TestSpectral(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6547)
        self.signs = self.rng.choice([-1.0, 1.0], SIZE)
        self.secret = hashlib.sha256(b"synthetic carrier fixture").digest()
        self.sketch = Sketch(self.secret, 21, cache=True)

    def test_orthonormal_and_band_partition(self):
        x = self.rng.normal(size=SIZE)
        np.testing.assert_allclose(x, latent_to_dct(dct_to_latent(x)), atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(x), np.linalg.norm(dct_to_latent(x)), places=10)
        self.assertEqual(set(GAMMA), {0.0, 0.30, 0.45, 0.55})
        self.assertTrue((GAMMA[RADIUS < 12] == 0.0).all())

    def test_draft_release_and_reconstruction(self):
        z = self.sketch.embed(self.signs, features())
        self.assertEqual(z.shape, (4, 64, 64))
        self.assertEqual(z.dtype, np.float32)
        draft = self.sketch.draft(self.signs)
        a, b = map(latent_to_dct, (draft, z))
        np.testing.assert_allclose(a[RADIUS < 12], b[RADIUS < 12], atol=4e-7)
        self.assertGreater(np.linalg.norm(a - b), 5.0)
        np.testing.assert_array_equal(np.sign(b), self.signs)
        np.testing.assert_array_equal(Sketch(self.secret, 21).embed(self.signs, features()), z)
        self.assertFalse(np.array_equal(draft, Sketch(self.secret, 22).draft(self.signs)))

    def test_score_identities_and_correction(self):
        w = latent_to_dct(self.sketch.embed(self.signs, features()))
        r = self.sketch.observe(w, self.signs, features(0.81))
        self.assertAlmostEqual(
            sum(WEIGHTS[k] * r.scores[k] for k in WEIGHTS), r.scores["pooled"], places=12
        )
        self.assertAlmostEqual(np.mean(r.cells), r.scores["local_grid"], places=12)
        self.assertLess(abs(r.scores["pooled"] - 0.81), 0.07)
        self.assertAlmostEqual(r.se("pooled", 0.0) ** 2, 1 / r.information, places=12)
        self.assertGreater(r.se("pooled", 0.8), r.se("pooled", 0.0))
        self.assertAlmostEqual(r.se("pooled", -0.8), r.se("pooled", 0.8))
        self.assertAlmostEqual(r.se("cell", 0.0) / r.se("local_grid", 0.0), 4.0)
        for key, alpha in WEIGHTS.items():
            self.assertAlmostEqual(
                r.se(key, 0.8), r.se("pooled", math.sqrt(alpha) * 0.8) / math.sqrt(alpha)
            )
        v = 0.0
        for b in r.bands.values():
            if b.active:
                d = b.gain * b.gamma
                k = b.gamma * 0.8 / math.sqrt(1.0 - b.gamma**2)
                v += b.n * (d / b.residual) ** 2 * (b.residual + k * k)
        self.assertAlmostEqual(r.se("pooled", 0.8) ** 2, v / r.information**2, places=12)

    def test_mismatched_query_and_erased_band(self):
        w = latent_to_dct(self.sketch.embed(self.signs, features()))
        w[RADIUS >= 40] = 0.0
        r = self.sketch.observe(w, self.signs, features(0.0))
        self.assertFalse(r.bands["high"].active)
        self.assertGreater(r.information, 0.0)
        self.assertLess(abs(r.scores["pooled"]), 0.13)
        blank = self.sketch.observe(np.zeros(SIZE), self.signs, features())
        self.assertFalse(blank.scores)
        self.assertTrue(math.isinf(blank.se("pooled", 0.1)))

    def test_local_projection_is_indexed_by_cell(self):
        query = features()
        query["local_grid"][0] *= -1
        r = self.sketch.observe(
            latent_to_dct(self.sketch.embed(self.signs, features())), self.signs, query
        )
        self.assertEqual(int(np.argmin(r.cells)), 0)
        self.assertLess(r.cells[0], 0.0)

    def test_reject_invalid_inputs(self):
        for i in (-1, 2**32, True):
            with self.assertRaises(ValueError):
                Sketch(self.secret, i)
        for bad in (np.zeros(2), np.array([1.0, np.nan]), np.empty(0)):
            with self.assertRaises(ValueError):
                unit(bad)
        with self.assertRaises(ValueError):
            self.sketch.embed(self.signs, {"sscd": np.ones(5)})
        with self.assertRaises(ValueError):
            self.sketch.embed(np.zeros(SIZE), features())
        with self.assertRaises(ValueError):
            self.sketch.embed(self.signs, dict(features(), local_grid=np.ones((15, 4))))

    def test_descriptor_scales_and_dimension_contract(self):
        x = self.rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        np.testing.assert_allclose(luminance(x), luminance(x / 255.0))
        with self.assertRaises(ValueError):
            luminance(x.astype(np.float64))
        with self.assertRaises(ValueError):
            luminance(np.zeros((64, 64, 3), np.uint8))
        b = visual_bundle(
            self.rng.normal(size=512), self.rng.normal(size=1536), self.rng.normal(size=(256, 1536)), x
        )
        self.assertEqual(b["local_grid"].shape, (16, 128))
        self.assertEqual(b["dinov2"].shape, (256,))
        for v in b.values():
            np.testing.assert_allclose(np.linalg.norm(v, axis=-1), 1.0, atol=1e-10)
        self.assertEqual(drift(b["sscd"], b["sscd"])["bits"], 0)

    def test_packed_binary_solver_boundary_widths(self):
        for k in (1, 32, 63, 64, 68, 127):
            matrix = np.vstack(
                [self.rng.integers(0, 2, (18, k), dtype=np.uint8), np.eye(k, dtype=np.uint8)]
            )
            expected = self.rng.integers(0, 2, k, dtype=np.uint8)
            lo, hi = _pack_gf2_matrix(matrix)
            found = gf2_row_reduce_and_solve_packed(lo, hi, (matrix @ expected) & 1, k)
            np.testing.assert_array_equal(expected, found)
            zeros = np.zeros(k, dtype=np.uint64)
            self.assertIsNone(
                gf2_row_reduce_and_solve_packed(zeros, zeros, np.zeros(k, dtype=np.uint8), k)
            )
