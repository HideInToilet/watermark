"""Independent checks for the real Fourier representation and zero-bit control."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.frontier.eigen_codec import (
    SIZE,
    carrier,
    coordinates,
    fourier,
    full_latent,
    parameters,
    spatial,
    unmarked,
)
from experiments.frontier.eigen_inputs import PUBLIC, verify
from experiments.frontier.eigen_prepare import generate, location, verify_shard
from experiments.frontier.suite import EDITS, load


class TestEigen(unittest.TestCase):
    def test_public_groups(self):
        inputs = verify(load(PUBLIC))
        self.assertEqual(sum(v["marked"] for v in inputs["basis"]), 400)
        self.assertEqual(sum(len(a) for a in inputs.values()), 3524)
        inputs["variance"][0]["uid"] = inputs["dimension"][0]["uid"]
        with self.assertRaises(ValueError):
            verify(inputs)

    def test_real_basis_pair_order_parseval(self):
        a = np.stack([unmarked(i) for i in range(4)]).astype(float)
        x = fourier(a)
        self.assertEqual(x.shape, (4, SIZE))
        np.testing.assert_allclose(spatial(x), a, atol=1e-12)
        np.testing.assert_allclose(x @ x.T, a.reshape(4, -1) @ a.reshape(4, -1).T, atol=1e-8)
        dc, first, second, idx, ra, rb = coordinates()
        np.testing.assert_array_equal(np.sort(np.r_[dc, first, second]), np.arange(SIZE))
        np.testing.assert_array_equal(np.sort(np.r_[idx, ra, rb]), np.arange(SIZE))
        self.assertEqual(len(dc), 16)
        np.testing.assert_allclose(x[:, :4], a.sum((2, 3)) / 64, atol=1e-11)
        s = spatial(np.eye(1, SIZE, 4)[0])
        self.assertAlmostEqual(s[0, 0, 0], math.sqrt(2) / 64)
        self.assertAlmostEqual(s[0, 0, 16], 0)
        self.assertAlmostEqual(s[0, 0, 32], -math.sqrt(2) / 64)

    def test_independent_sign_checks(self):
        for n in (44, 1019, 1351, SIZE):
            k = carrier(bytes(32), n)
            rank, checks, rate = parameters(n)
            self.assertEqual(checks, len(k.support))
            self.assertEqual(rank, math.floor(math.log2(math.comb(n, 3))))
            self.assertAlmostEqual(1 - rate, 2 ** (-1 / rank))
            self.assertTrue(np.all(np.diff(k.support, axis=1) > 0))
            self.assertTrue(np.all(np.bitwise_xor.reduce(k.generator[k.support], axis=1) == 0))
        z = full_latent(bytes(32), 18)
        np.testing.assert_array_equal(np.abs(z), np.abs(unmarked(18)))
        var = np.full(SIZE, 1.5)
        self.assertGreater(k.measure(z.ravel(), var), 15.0)
        self.assertLess(carrier(b"X" * 32, SIZE).measure(z.ravel(), var), 5.0)
        with self.assertRaises(ValueError):
            k.measure(z.ravel(), np.zeros(SIZE))

    def test_reproducible_receiver_inputs(self):
        class Dummy:
            def generate(self, prompts, z):
                return [Image.new("RGB", (512, 512), (15, 19, 21)) for _ in z]

            def invert(self, images):
                return [{50: unmarked(21)} for _ in images]

        rows = [{**r, "text": "garden"} for r in load(PUBLIC)["basis"][:4]]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            generate(Dummy(), root, rows, "verified")
            target = location(root, "basis", 0)
            z, x = verify_shard(target, rows, "verified")
            self.assertEqual(x.shape, (len(z), len(EDITS), 4, 64, 64))
            with self.assertRaises(ValueError):
                verify_shard(target, rows, "changed")


if __name__ == "__main__":
    unittest.main()
