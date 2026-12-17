"""Numerical and decision checks for Lee et al. on the blind sign-layer protocol."""

import json
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.linalg import eigvalsh

from experiments.frontier import geometry, sembind

KEY = bytes(range(32))


def raw(carrier, index, cosine=0.6, distance=4.0):
    if index is None:
        cosine = distance = None
    result = {"index_hat": index, "carrier": carrier, "gcos": cosine, "lspd": distance}
    if carrier == "gspp":
        result["gs_matches"] = 144 if index is None else 170
    return result


class GeometryMetrics(unittest.TestCase):
    def test_global_cosine_and_local_covariance_invariances(self):
        rng = np.random.default_rng(4581)
        z = rng.normal(size=(4, 64, 64))
        self.assertAlmostEqual(geometry.gcos(z, -z), -1.0, places=12)
        self.assertAlmostEqual(geometry.gcos(z, 2 * z), 1.0, places=12)
        self.assertAlmostEqual(geometry.lspd(z, z), 0.0, places=12)
        offset = np.repeat(np.repeat(rng.normal(size=(4, 16, 16)), 4, axis=1), 4, axis=2)
        self.assertAlmostEqual(geometry.lspd(z, z + offset), 0.0, places=12)
        self.assertGreater(geometry.lspd(z, 2 * z), 2.0)
        self.assertAlmostEqual(geometry.lspd(np.zeros_like(z), np.zeros_like(z)), 0.0, places=12)
        with self.assertRaises(ValueError):
            geometry.gcos(z, np.zeros_like(z))
        for invalid in (z[0], z.ravel(), z[:, :, :63], z * np.nan):
            with self.assertRaises(ValueError):
                geometry.lspd(z, invalid)

    def test_all_local_distances_match_independent_generalized_eigenvalue_calculation(self):
        rng = np.random.default_rng(101)
        a, b = rng.normal(size=(2, 4, 64, 64))

        def covariance(x, i, j):
            patch = x[:, i : i + 4, j : j + 4].reshape(4, -1)
            return np.cov(patch, ddof=0) + np.eye(4) * 1e-6

        d = []
        for i in range(0, 64, 4):
            for j in range(0, 64, 4):
                values = eigvalsh(covariance(b, i, j), covariance(a, i, j))
                d.append(np.linalg.norm(np.log(values)))
        reference = np.mean(sorted(d)[-5:])
        self.assertAlmostEqual(geometry.lspd(a, b), reference, places=12)
        self.assertAlmostEqual(geometry.lspd(b, a), reference, places=12)

    def test_blind_reference_and_shared_carriers(self):
        for carrier in ("gspp", "prc"):
            backend = Mock()
            backend.generate.side_effect = lambda p, z: list(z)
            original = sembind.Adapter(carrier, backend)
            detector = geometry.Adapter("gcos_" + carrier, backend)
            args = (["test"], KEY, [23543], [8332])
            z = original.issue(*args)[0]
            np.testing.assert_array_equal(detector.issue(*args)[0], z)
            rows = detector.score(["x", "x"], [{50: z}, {50: z}], [KEY, KEY[::-1]])
            json.dumps(rows, allow_nan=False)
            self.assertEqual(rows[0]["index_hat"], 8332)
            self.assertGreater(rows[0]["gcos"], 0.9)
            self.assertGreater(rows[0]["lspd"], 0.0)
            self.assertIsNone(rows[1]["index_hat"])
            self.assertIsNone(rows[1]["gcos"])
            self.assertIsNone(rows[1]["lspd"])
            self.assertEqual(
                rows[0], geometry.Adapter("lspd_" + carrier, None).score(["x"], [{50: z}], [KEY])[0]
            )
            with self.assertRaises(ValueError):
                detector.score(["x"], [], [KEY])


class GeometryThresholds(unittest.TestCase):
    def test_only_valid_clean_readings_set_the_threshold(self):
        for method in geometry.METHODS:
            carrier = geometry.CARRIERS[method]
            nulls = [raw(carrier, None)] * 1000
            genuine = [
                {**raw(carrier, i if i else None, i / 100, 100 - i), "_task": "clean"}
                for i in range(80)
            ]
            extras = [{**raw(carrier, 3, -1.0, 400.0), "_task": "blur3"}] * 80
            point = geometry.calibrate(method, nulls, genuine + extras)
            self.assertEqual(point, geometry.calibrate(method, nulls, genuine[::-1]))
            self.assertEqual(point["decoded"], 79)
            self.assertEqual(point["clean"], 80)
            self.assertEqual(point["threshold"], 0.01 if method.startswith("gcos") else 99)
            self.assertEqual(geometry.classify(method, genuine[0], point), "N")
            self.assertEqual(geometry.classify(method, genuine[1], point), "W")
            self.assertEqual(geometry.classify(method, extras[0], point), "F")
            self.assertEqual(json.loads(json.dumps(point)), point)
            with self.assertRaises(ValueError):
                geometry.classify(method, genuine[0])
            with self.assertRaises(ValueError):
                geometry.calibrate(method, nulls, genuine[1:])
            with self.assertRaises(ValueError):
                geometry.calibrate(method, nulls[:-1], genuine)

    def test_null_audit_does_not_refit_the_clean_cutoff(self):
        eligible = raw("gspp", 12)
        clean = [{**eligible, "_task": "clean"}] * 80
        absent = raw("gspp", None)
        method = "gcos_gspp"
        point = geometry.calibrate(method, [absent] * 995 + [eligible] * 5, clean)
        self.assertEqual(point["threshold"], 0.6)
        with self.assertRaises(ValueError):
            geometry.calibrate(method, [absent] * 994 + [eligible] * 6, clean)
        with self.assertRaises(ValueError):
            geometry.calibrate(method, [absent] * 1000, [{**absent, "_task": "clean"}] * 80)
        for bad in (
            raw("prc", 5),
            {**eligible, "gs_matches": 166},
            {**eligible, "index_hat": 2**32},
            {**eligible, "gcos": float("nan")},
            {**absent, "lspd": 2},
        ):
            with self.assertRaises(ValueError):
                geometry.classify(method, bad, point)
        with self.assertRaises(ValueError):
            geometry.classify("lspd_gspp", eligible, point)
