import unittest

import numpy as np

from experiments.sd21.archive import calibration
from experiments.sd21.calibrate import fit
from experiments.sd21.controls import audit, loo, projections
from experiments.sd21.replay import classify, paired, summary


class TestControls(unittest.TestCase):
    def test_projection_shapes_and_rank(self):
        sample = projections(12)
        for key, n in (("one", 1), ("three", 3), ("early", 1)):
            expected = np.broadcast_to(np.eye(n), (12, n, n))
            rows = sample[key]
            np.testing.assert_allclose(rows @ rows.transpose(0, 2, 1), expected, atol=1e-12)
            np.testing.assert_array_equal(rows, projections(12)[key])
        np.testing.assert_array_equal(sample["one"], sample["three"][:, :1])
        np.testing.assert_array_equal(sample["early"][:, :, 3], 0.0)

    def test_test_values_cannot_change_fitted_controls(self):
        x = np.random.default_rng(512).standard_normal((3, 10, 4, 16))
        labels = np.array([0, 0, 1, 1, 2, 2, -1, -1, -1, -1])
        fitted = loo(x, labels)
        x[:, labels == -1] *= -1
        changed = loo(x, labels)
        for a, b in zip(fitted[:2], changed[:2], strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(np.allclose(fitted[2], changed[2]))
        with self.assertRaises(ValueError):
            loo(x, labels.clip(-1, 1))

    def test_gate_equivalence(self):
        rows, nominal = calibration()
        for arm, values in rows.items():
            policy = fit(values, arm)
            controls = audit(values, policy, draws=3)
            self.assertAlmostEqual(controls["fixed"]["transfer"]["limit"], policy.distance_max)
            self.assertEqual(sum(controls["exposed"]), 0)
            self.assertEqual(
                controls["fixed"]["endpoint"]["dimensions_per_band"],
                controls["random"]["one"]["dimensions_per_band"],
            )
            self.assertEqual(
                controls["fixed"]["orthogonal"]["dimensions_per_band"],
                controls["random"]["three"]["dimensions_per_band"],
            )
            data = summary([classify(r, policy, nominal[arm]) for r in values])
            self.assertEqual(data["wrong_index"], 0)
            self.assertEqual(data["states"]["integrated"]["n"], 96)

    def test_four_keys_are_the_units(self):
        first = [
            {"block": str(k), "position": k, "condition": str(c), "integrated": "W"}
            for k in range(4)
            for c in range(9)
        ]
        second = [dict(v, integrated="U" if v["block"] == "1" else "W") for v in first]
        summary = paired(first, second)
        self.assertEqual(summary["W"]["resamples"], 256)
        self.assertEqual(summary["W"]["key_differences"], [0, 9, 0, 0])
        self.assertEqual(summary["W"]["source_positive"], 1)
        self.assertEqual(summary["W"]["difference"], 0.25)
        self.assertEqual(summary["F"]["difference"], 0.0)
        with self.assertRaises(ValueError):
            paired(first, second[::-1])
