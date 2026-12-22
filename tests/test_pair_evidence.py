import itertools
import unittest

import numpy as np
from experiments.paired21 import audit_panel as q
from experiments.paired21 import paired_analysis as a


class Supplement(unittest.TestCase):
    def test_retention_inclusive_ties(self):
        normals = [None, -0.4, 0.2, 0.3, 0.5, 0.5, 0.6, 0.7]
        edited = [None, 0.2, 0.5, 0.5]
        for controls in ([None, 0.3], [0.2, 0.6], [None]):
            for limit in range(len(edited) + 1):

                def n(xs, cut):
                    return sum(v is not None and v >= cut for v in xs)

                cuts = [-2.0, -0.4, 0.2, 0.3, 0.5, 0.6, 0.7, 2.0]
                optimum = max(
                    n(normals, v) for v in cuts if n(edited, v) <= limit and n(controls, v) == 0
                )
                self.assertEqual(optimum, q.ceiling(normals, edited, controls, limit))
        with self.assertRaises(ValueError):
            q.ceiling(normals, edited, [], 5)

    def test_bound_including_zero_product(self):
        self.assertEqual(q.lower_bound([1, -1, 1]), -1)
        for arr in ([], [np.nan], [2.3]):
            with self.assertRaises(ValueError):
                q.lower_bound(arr)
        self.assertAlmostEqual(q.lower_bound([0.25] * 50), 1.25 * 0.05 ** (1 / 50) - 1)

    def test_bound_small_independent_population(self):
        # Unequal Bernoulli chances and arbitrary in-block dependence are allowed.
        probs = [0.3, 0.6, 0.2, 0.8, 0.85, 0.5]
        for alpha in [0.05, 0.25, 0.5]:
            error = 0.0
            truth = 2 * np.mean(probs) - 1
            for outcome in itertools.product((-1, 1), repeat=len(probs)):
                p = np.prod([v if x == 1 else 1 - v for x, v in zip(outcome, probs, strict=True)])
                if q.lower_bound(outcome, alpha) > truth + 1.0e-12:
                    error += p
            self.assertLessEqual(error, alpha + 1.0e-12)

    def test_imports_data_and_fixed_estimands(self):
        result = q.verify()
        self.assertEqual(result["allowance"], 24)
        self.assertEqual(result["complete"], 795)
        self.assertEqual(result[a.TRIP]["ceiling"], 5770)
        self.assertEqual([result[m]["complete_joint"] for m in a.METHODS], [778, 756])
        snapshot = q.read("paired.json")["all"]
        for stage, expected in [("common", (970, 904, 947, 764)), ("native", (984, 848, 956, 712))]:
            observed = snapshot[stage]
            self.assertEqual(
                tuple(
                    observed[field][method]
                    for field in ("joint", "strict")
                    for method in ("lite", "tripwire")
                ),
                expected,
            )
            for m in a.METHODS:
                self.assertEqual(observed[m]["accepted_wrong_id"], 0)
                self.assertTrue(all(not observed[m][t]["accepted"] for t in a.CONTROLS))

    def test_alignment_rejects_stale_images(self):
        rows = a.load(a.ROOT / "blind.csv.gz")
        scores = q.read("alignment.json")
        scores[8]["image"] = "e" * 64
        with self.assertRaises(ValueError):
            q.alignment(rows, scores)


if __name__ == "__main__":
    unittest.main()
