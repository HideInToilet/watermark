"""The historical tuning control uses the same thresholds and mandatory gates as each adapter."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from experiments.budget import operating as o
from experiments.frontier import tripwire


class TestOperating(unittest.TestCase):
    def test_registered_cutoffs(self):
        data = o.suite.load(Path(o.__file__).with_suffix(".json"))
        self.assertEqual(data["protocol"], o.digest(o.protocol()))
        self.assertEqual(set(data["choices"]), set(o.EXTERNAL))
        for m, r in data["choices"].items():
            self.assertEqual(r["controls"], o.protocol()["reference_points"][m]["null_digest"])
            self.assertLessEqual(r["historical_tally"]["unmarked"], 5)
            self.assertGreaterEqual(r["rank_bound"], r["historical_tally"]["all_safe"])
            self.assertIn(next(iter(r["point"].values())), o.allowed(m))

    def test_ordering_bound(self):
        a = np.full((4, 9), 10.0)
        a[:, 6:] = 2
        a[1, 6] = 10
        a[2, 4] = 1
        a[3, 3] = -np.inf
        self.assertEqual(o.upper_bound(a), 1)
        for t in range(1, 14):
            self.assertLessEqual(o.summary(a, np.array([3]), t)["all_safe"], 1)

    def test_gate_preservation(self):
        self.assertTrue(np.isneginf(o.statistic("gspp_s", {"index_hat": None, "matches": 256})))
        self.assertTrue(np.isneginf(o.statistic("tripwire_gspp", {"index_hat": 4, "mismatch": None})))
        self.assertEqual(o.allowed("tripwire_gspp"), (tripwire.NATIVE, tripwire.STRICT))
        self.assertEqual(o.statistic("seal", {"matches": 12}), 12)
        with self.assertRaises(ValueError):
            o.cutoff("tripwire_gspp", -12)
        with self.assertRaises(ValueError):
            o.cutoff("seal", 1025)

    def test_null_cap(self):
        signed = [
            {"position": i, "task": t, "raw": {"matches": 12 if t in o.suite.BENIGN else 7}}
            for i in range(500)
            for t in o.CONDITIONS
        ]
        cal = [
            {"position": i, "task": "unmarked", "raw": {"matches": 12 if i < 6 else 4}}
            for i in range(1000)
        ]
        result = o.tune("seal", signed, cal)
        self.assertGreater(result["point"]["minimum_matches"], 12)
        self.assertEqual(result["historical_tally"]["all_safe"], 0)
        cal[5]["raw"]["matches"] = 2
        result = o.tune("seal", signed, cal)
        self.assertEqual(result["point"]["minimum_matches"], 12)
        self.assertEqual(result["historical_tally"]["all_safe"], 500)
        self.assertEqual(result["historical_tally"]["unmarked"], 5)


if __name__ == "__main__":
    unittest.main()
