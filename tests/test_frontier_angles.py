"""Numerical controls for angular embeddings and keyed recovery, without diffusion models."""

import unittest

import numpy as np
from scipy.stats import binom

from experiments.frontier import hilbert, orthogonal, suppression
from experiments.frontier.controls import unmarked
from experiments.frontier.inputs import panel
from experiments.frontier.suite import issuer_key, origin


class TestHilbert(unittest.TestCase):
    def test_grid_and_sites(self):
        path = hilbert.curve(6)
        self.assertEqual(len(np.unique(path, axis=0)), 4096)
        np.testing.assert_array_equal(np.abs(np.diff(path, axis=0)).sum(axis=1), np.ones(4095))
        for order, expected in ((6, 797), (7, 3240)):
            pairs = hilbert.support(order)
            self.assertEqual(pairs.shape, (expected, 2, 2))
            positions = pairs.reshape(-1, 2)
            both = np.vstack([positions, -positions % (2**order)])
            self.assertEqual(len(np.unique(both, axis=0)), 4 * expected)
        sites = hilbert.Sites(bytes(32))
        for row in sites.assignment.reshape(5, 256):
            np.testing.assert_array_equal(np.sort(row), np.arange(256))
        for i in range(256):
            channels = np.where(sites.assignment == i)[0] // 64 % 4
            self.assertEqual(len(set(channels)), 4)

    def test_exact_angular_embedding(self):
        sites = hilbert.Sites(bytes(range(32)))
        x = unmarked(403)
        marked = sites.embed(x)
        before, after = map(hilbert.transform, (x, marked))
        np.testing.assert_allclose(np.abs(after), np.abs(before), atol=1e-12)
        phase = sites.relative(after)
        confidence = (phase.real / np.abs(phase)) * (2.0 * sites.owner[sites.assignment] - 1)
        self.assertGreaterEqual(confidence.min(), 0.3 - 1e-12)
        for q in (0, 1, -1):
            result = sites.decode(np.rot90(marked, q, axes=(1, 2)))
            self.assertEqual((result["matches"], result["angle"]), (256, 90 * q))
        other = hilbert.Sites(b"a" * 32)
        self.assertNotEqual(other.decode(marked)["matches"], 256)

    def test_working_points(self):
        for alpha, a in ((1e-2, 148), (1e-6, 167)):
            self.assertLessEqual(binom.sf(a - 1, 256, 0.5), alpha)
            self.assertGreater(binom.sf(a - 2, 256, 0.5), alpha)
        for score, result in ((147, "N"), (148, "W")):
            self.assertEqual(hilbert.classify("hilbert", {"matches": score}), result)
        checks = [{"matches": 140}] * 995 + [{"matches": 153}] * 5
        self.assertEqual(hilbert.calibrate("hilbert", checks), {"minimum_matches": 141})


class TestSuppression(unittest.TestCase):
    def test_transforms_and_keys(self):
        self.assertEqual(len(orthogonal.identifiers()), 22)
        self.assertEqual(origin("suppression_sign"), "suppression")
        for src in ["test", "null_cal", "null_test"]:
            r = panel()[src][0]
            self.assertEqual(issuer_key("suppression", r), issuer_key("suppression_sign", r))
        q = orthogonal.haar(bytes(range(32)), 128)
        np.testing.assert_array_equal(q, orthogonal.haar(bytes(range(32)), 128))
        self.assertLess(orthogonal.check(q, 128), 2e-5)
        with self.assertRaises(ValueError):
            orthogonal.check(q * 2, 128)

    def test_blind_decoding(self):
        key = bytes(range(32))
        a, b = [suppression.RotationCode(key, hard=h) for h in (True, False)]
        x = a.encode(key, 20261217)
        np.testing.assert_array_equal(x, b.encode(key, 20261217))
        self.assertGreater(np.linalg.norm(x - a.encode(key, 20261218)), 100.0)
        for m, code in [("suppression_sign", a), ("suppression", b)]:
            y = code.recover(x)
            np.testing.assert_array_equal(y, x)
            raw = suppression.detect(x, code.recover)
            self.assertEqual(suppression.classify(m, raw), "W")
            self.assertIsNone(raw["second"])

    def test_original_reference_for_both_decodes(self):
        x = np.array([0.6, 0.8])
        observed = []

        def recover(v):
            observed.append(v.copy())
            return np.eye(2)[len(observed) - 1]

        row = suppression.detect(x, recover)
        np.testing.assert_allclose(observed[1], [0, 0.8])
        self.assertAlmostEqual(row["second"], 0.8)
        self.assertEqual(suppression.classify("suppression", row), "W")
        failed = suppression.detect(x, lambda _: None)
        self.assertEqual(failed, {"first": None, "second": None})
        self.assertEqual(suppression.classify("suppression", failed), "N")
        with self.assertRaises(ValueError):
            suppression.classify("suppression", {"first": None, "second": 1.0})


if __name__ == "__main__":
    unittest.main()
