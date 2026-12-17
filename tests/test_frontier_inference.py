"""Pairing, binomial intervals, key-block dependence and family-wise correction."""

import unittest
from itertools import product

import numpy as np
from scipy.stats import binomtest

from experiments.frontier.inference import (
    ALPHA,
    BOOTSTRAPS,
    COMPARATORS,
    ENDPOINTS,
    GS_CANDIDATE,
    GS_COMPARATORS,
    apply_correction,
    clopper,
    exact,
    holm,
    interval,
    paired,
    resamples,
)


class TestInference(unittest.TestCase):
    def test_exact_enumeration(self):
        for x in ([0, 0, 0], [1, 2, -4], [5, -5, 1, 5, 0, -1, 5], [-5, -5, -5], [1, -1, 1, 0, 1, -1]):
            outcomes = [abs(np.dot(x, s)) for s in product((1, -1), repeat=len(x))]
            self.assertEqual(exact(x), sum(v >= abs(sum(x)) for v in outcomes) / len(outcomes))
        for a, b in ((10, 14), (11, 0), (7, 5), (171, 19), (100, 100)):
            self.assertAlmostEqual(exact([1] * a + [-1] * b), binomtest(a, a + b).pvalue)
        with self.assertRaises(ValueError):
            exact([0.2, 1.0, 0.1])

    def test_clopper_endpoints(self):
        for a, b in [(0, 200), (0, 1000), (198, 200), (200, 200), (112, 159)]:
            self.assertTrue(np.allclose(clopper(a, b), binomtest(a, b).proportion_ci()))
        self.assertGreater(clopper(0, 1000)[1], 0.003)
        with self.assertRaises(ValueError):
            clopper(-1, 1)

    def test_paired_direction_and_blocks(self):
        k = np.arange(200) // 20
        theirs = np.zeros(200, dtype=np.int8)
        ours = np.ones(200, dtype=np.int8)
        result = paired(ours, theirs, k, 1)
        self.assertEqual(result["key_p"], 2 / 1024)
        self.assertEqual(result["source_p"], 2 ** (-199))
        self.assertEqual(result["lo"], 1)
        self.assertEqual(result["hi"], 1)
        self.assertEqual(paired(theirs, ours, k, 1, lower=True)["advantage"], 1)
        z = np.zeros(200, dtype=np.int8)
        z[:20] = 5
        result = paired(z, theirs, k, 5)
        self.assertEqual(result["advantage"], 0.1)
        self.assertEqual(result["keys_better"], 1)
        self.assertEqual(result["key_p"], 1.0)
        self.assertEqual(result["lo"], 0.0)
        rng = resamples(10)
        self.assertEqual(rng.shape, (BOOTSTRAPS, 10))
        np.testing.assert_array_equal(rng.sum(1), 10)
        self.assertEqual(interval([1], [1]), (None, None))

    def test_holm_includes_all_hypotheses(self):
        self.assertEqual((len(COMPARATORS), len(GS_COMPARATORS)), (35, 6))
        self.assertEqual(ALPHA, 0.025)
        focus = [
            {"method": m, "task": t, "source_p": 1, "key_p": 1, "lo": 0.02}
            for m in GS_COMPARATORS
            for t in ENDPOINTS
        ]
        focus[0].update(source_p=0.001, key_p=0.0005)
        focus[1].update(source_p=0.0011)
        with self.assertRaises(ValueError):
            apply_correction(focus)
        a = apply_correction(focus, GS_CANDIDATE)
        self.assertEqual(sum(v["supported"] for v in a), 1)
        self.assertEqual(sum(v["key_supported"] for v in a), 1)
        self.assertAlmostEqual(a[0]["holm_p"], 0.024)
        p = [0.1, 0.02, 0.005, 0.02]
        np.testing.assert_allclose(holm(p), [0.1, 0.06, 0.02, 0.06])
        complete = [
            {"method": m, "task": t, "source_p": 1, "key_p": 1, "lo": 0.0}
            for m in COMPARATORS
            for t in ENDPOINTS
        ]
        complete[0].update(source_p=0.0001, lo=0.01)
        complete[1].update(source_p=0.00011, lo=0.0)
        self.assertEqual(sum(v["supported"] for v in apply_correction(complete)), 1)
        self.assertEqual(complete[0]["holm_p"], 0.0001 * len(complete))
        with self.assertRaises(ValueError):
            apply_correction(complete[:-1])
        with self.assertRaises(ValueError):
            holm([np.nan, 0.01])


if __name__ == "__main__":
    unittest.main()
