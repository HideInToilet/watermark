"""Independent checks for the real Fourier representation and zero-bit control."""

import math
import tempfile
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.frontier.eigen import Coordinates, calibrate, classify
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
from experiments.frontier.eigen_fit import criterion, diagonalize, regularize, variance
from experiments.frontier.eigen_inputs import PUBLIC, verify
from experiments.frontier.eigen_prepare import generate, location, verify_shard
from experiments.frontier.suite import EDITS, load


class TestEigen(unittest.TestCase):
    def test_mutual_covariance_and_ordering(self):
        samples = np.random.default_rng(33).normal(size=(42, 13))
        cov = np.cov(samples.T, bias=True)
        corr = np.corrcoef(samples.T)
        np.fill_diagonal(corr, 0.0)
        best = np.argsort(-np.abs(corr), axis=1, kind="stable")[:, :3]
        reference = np.zeros_like(cov)
        for i in range(len(reference)):
            for j in range(len(reference)):
                if i == j or (j in best[i] and i in best[j]):
                    reference[i, j] = cov[i, j]
        a, count = regularize(samples, 3)
        self.assertEqual(count, np.count_nonzero(np.tril(reference, k=-1)))
        reference += np.outer(samples.mean(axis=0), samples.mean(axis=0))
        np.testing.assert_allclose(a, reference, atol=1e-11)
        eig, u = diagonalize(a)
        np.testing.assert_allclose((u * eig) @ u.T, reference, atol=1e-11)
        np.testing.assert_allclose(u.T @ u, np.eye(len(a)), atol=1e-12)
        self.assertTrue((np.diff(eig) >= 0).all())

    def test_dimension_criterion_exhaustive(self):
        rng = np.random.default_rng(484)
        x = rng.normal(size=(4, 48))
        y = x[:, None, :] + rng.normal(size=(4, 3, 48))
        s, profile = criterion(x, y)
        brute = []
        for d in range(44, 49):
            chi = np.sign(x[:, None, :d] * y[:, :, :d])
            triplets = np.array(list(combinations(range(d), 3)))
            lower = np.prod(chi[:, :, triplets], axis=-1).mean((0, 2)).min()
            _, r, eta = parameters(d)
            brute.append(lower * math.sqrt(r) * (1 - 2 * eta) ** 3)
        np.testing.assert_allclose(brute, profile, atol=1e-12)
        self.assertEqual(s, 44 + np.argmax(brute))
        np.testing.assert_allclose(variance(x, y), np.mean((y - x[:, None, :]) ** 2, (0, 1)))

    def test_subspace_replacement_preserves_outside_component(self):
        rng = np.random.default_rng(58)
        q, _ = np.linalg.qr(rng.standard_normal((SIZE, 64)))
        key = bytes(32)
        for m, base in (("eigen_fourier", None), ("eigen_learned", q)):
            reader = Coordinates(m, np.full(64, 0.8), base)
            signal = reader.encode(key, [104])
            np.testing.assert_array_equal(
                np.sign(reader.project(signal)[0]), carrier(key, 64).encode(104)
            )
            d = fourier(signal[0]) - fourier(unmarked(104))
            residual = d[64:] if base is None else d - (d @ q) @ q.T
            self.assertLess(np.linalg.norm(residual), 1e-5)

    def test_receiver_calibration_order_statistics(self):
        v = [{"score": i / 100} for i in range(1000)]
        for native, expected in ((True, 9), (False, 5)):
            method = "eigen_fourier"
            p = calibrate(method, v, native=native)
            self.assertEqual(sum(classify(method, r, p) == "W" for r in v), expected)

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
