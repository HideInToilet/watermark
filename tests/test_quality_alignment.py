"""Numerical checks for split-wise prompt alignment."""

import unittest

import numpy as np

from experiments.budget.protocol import CANDIDATE
from experiments.visual_quality.clip_report import METHODS, compare


class PromptAlignmentTest(unittest.TestCase):
    def test_paired_deltas_use_common_sources(self):
        a = np.tile([0.31, 0.33], 250)
        scores = {k: a.copy() for k in METHODS}
        scores[CANDIDATE][::2] += 0.01
        scores[CANDIDATE][1::2] -= 0.02
        results = compare(scores, np.arange(500) // 20)
        self.assertEqual(len(results), 15)
        for r in results:
            self.assertEqual(r["n"], 500 if r["stratum"] == "all" else 250)
            d = {"COCO": 0.01, "SDP": -0.02, "all": -0.005}[r["stratum"]]
            for k in ("lo", "hi", "delta"):
                self.assertAlmostEqual(r[k], d if r["method"] == CANDIDATE else 0)
            for k in ("lite_lo", "lite_hi", "lite_minus_method"):
                self.assertAlmostEqual(r[k], 0 if r["method"] == CANDIDATE else d)

    def test_requires_complete_inputs(self):
        with self.assertRaises(ValueError):
            compare({}, np.arange(500) // 20)
        scores = {k: np.ones(499) for k in METHODS}
        with self.assertRaises(ValueError):
            compare(scores, np.arange(500) // 20)
