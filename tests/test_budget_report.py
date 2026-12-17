"""Unit checks for paired endpoints, key-level tests and timing denominators."""

from __future__ import annotations

import unittest

import numpy as np

from experiments.budget import archive, report
from experiments.budget.develop import OPTIONS
from experiments.budget.engine import CONDITIONS
from experiments.budget.metrics import SCALES, count_endpoints
from experiments.budget.protocol import ARMS, CANDIDATE, PRIMARY
from experiments.budget.select import negative_point
from experiments.frontier.suite import BENIGN, QUERY


class TestBudgetMetrics(unittest.TestCase):
    def test_require_all_benign_and_reject_both_rewrites(self):
        indicators = {t: np.full(6, int(t in BENIGN), dtype=int) for t in CONDITIONS}
        indicators["clean"][0] = 0
        indicators["median7"][1] = 0
        indicators["reprompt_sd21"][[2, 3]] = 1
        indicators["reprompt_sd15"][[3, 4]] = 1
        indicators["wrong_key"][5] = 1
        results = count_endpoints(indicators)
        self.assertEqual(results[PRIMARY].tolist(), [0, 0, 0, 0, 0, 1])
        self.assertEqual(results["edits"].tolist(), [5, 4, 5, 5, 5, 5])
        self.assertEqual(results["rewrites"].tolist(), [0, 0, 1, 2, 1, 0])
        self.assertEqual(results["any_rewrite"].tolist(), [0, 0, 1, 1, 1, 0])
        del indicators["jpeg70"]
        with self.assertRaises(ValueError):
            count_endpoints(indicators)

    def test_pairs_use_blocks_and_fixed_families(self):
        vectors = {}
        for m in ARMS:
            for mode in ("matched", "native"):
                values = {t: np.zeros(1000 if t == "unmarked" else 500, dtype=int) for t in SCALES}
                if m == CANDIDATE:
                    values[PRIMARY][:] = 1
                    values["edits"][:] = 5
                else:
                    values["reprompt_sd15"][:] = 1
                vectors[m, mode] = values
        rows = report.comparisons(
            vectors, {"test": np.arange(500) // 20, "negative": np.arange(1000) % 25}
        )
        primary = [r for r in rows if r["family"] == "primary"]
        secondary = [r for r in rows if r["family"] == "secondary"]
        focus = report.comparisons(
            {k: v for k, v in vectors.items() if k[0] in archive.scope(True)},
            {"test": np.arange(500) // 20, "negative": np.arange(1000) % 25},
            primary=True,
        )
        self.assertEqual(focus, [r for r in rows if r["comparator"] in archive.scope(True)])
        self.assertEqual(len(primary), 3)
        self.assertEqual(len(secondary), 12)
        for r in primary:
            self.assertEqual(r["advantage"], 1)
            self.assertEqual(r["keys_better"], 25)
            self.assertAlmostEqual(r["key_p"], 2 ** (-24))
            self.assertAlmostEqual(r["key_p_holm"], 3 * 2 ** (-24))
        for r in secondary:
            if r["metric"] == "edits":
                self.assertEqual(r["denominator"], 2500)
                self.assertEqual(r["n_sources"], 500)
                self.assertEqual(r["keys_better"], 25)
            if r["metric"] == "reprompt_sd15":
                self.assertEqual(r["advantage"], 1)
                self.assertEqual(r["lower_better"], 1)
        self.assertTrue(all(r["key_p_holm"] is None for r in rows if r["family"] == "descriptive"))

    def test_cost_excludes_edits_other_issuers_and_attacker(self):
        times = {t: {"render": 800, "verify": 4} for t in QUERY}
        times["clean"] = {"render": 8, "verify": 8, "attack_only": 500}
        times["wrong_key"] = {"read": 99}
        single = {
            "device": {"gpu": "device"},
            "runtime": times,
            "scores": [{"task": t, "raw": {}} for t in CONDITIONS for _ in range(4)],
        }
        result = report.signed_times("tripwire_gspp", [single, single])
        self.assertEqual(result["issue_s"], 2)
        self.assertEqual(result["verify_s"], 9 / 8)
        self.assertEqual(result["clean_verify_s"], 2)
        self.assertEqual(result["combined_s"], 25 / 8)
        self.assertEqual(result["n_verifications"], 64)
        self.assertEqual(result["guided_steps"], 100)

    def test_cost_pairs_retain_key_blocks_and_devices(self):
        rows = []
        for m in ARMS:
            for i in range(0, 500, 4):
                speed = 1.0 if m == CANDIDATE else 3.0
                v = (1 + i / 1000) * speed
                rows.append(
                    {
                        "method": m,
                        "first": i,
                        "card": str(i // 180),
                        "issue_s": v,
                        **{t + "_s": v / 2 for t in QUERY},
                    }
                )
        summary = report.cost_pairs(rows)
        only = [r for r in rows if r["method"] in archive.scope(True)]
        expected = [r for r in summary if r["comparator"] in archive.scope(True)]
        self.assertEqual(report.cost_pairs(only, primary=True), expected)
        with self.assertRaises(ValueError):
            report.cost_pairs(only)
        self.assertEqual(len(summary), 15)
        for row in summary:
            for name in ["fraction_saved", "fraction_lo", "fraction_hi", "min_by_card", "max_by_card"]:
                self.assertAlmostEqual(row[name], 2 / 3)
            self.assertEqual(row["faster_batches"], 125)
        rows[-1]["card"] = "9"
        with self.assertRaises(ValueError):
            report.cost_pairs(rows)

    def test_no_negative_panel_leakage(self):
        data = [
            {"position": i, "task": "unmarked", "raw": {"index_hat": None}, "query": str(i)}
            for i in range(1000)
        ]
        v = OPTIONS["one28b"]
        self.assertEqual(negative_point(data, "locked", v)["pass"], 0)
        data[10]["task"] = "clean"
        with self.assertRaises(ValueError):
            negative_point(data, "locked", v)
        with self.assertRaises(ValueError):
            archive.clean({"unmarked": [{"text": "private"}]})
        with self.assertRaises(ValueError):
            archive.clean({"unmarked": [{"secret": "private"}]})


if __name__ == "__main__":
    unittest.main()
