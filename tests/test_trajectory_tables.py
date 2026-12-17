import unittest
from pathlib import Path

import numpy as np

from experiments.sd21.controls import CONDITIONS, DRAWS, STAGES
from experiments.trajectory_tables import BUCKETS, NAMES, STATS, combine, latex, panel_rows, summarize


class TestTrajectoryTables(unittest.TestCase):
    def setUp(self):
        self.columns = [f"{s}/{c}" for s in STAGES for c in CONDITIONS]

    def test_paired_draws_are_summed_before_summarizing(self):
        hits = np.zeros((DRAWS, len(self.columns)), dtype=int)
        hits[::2, -1] = 4
        hits[1::2, -2] = 4
        hits[:, 0] = 2
        sample = combine(hits, self.columns, "content_pc")
        rows = list(summarize("three", sample, [1, 20, 2, 8]))
        self.assertEqual(rows[-1]["positive_draws"], DRAWS)
        self.assertEqual(rows[-1]["minimum"], 4)
        self.assertEqual(rows[-1]["maximum"], 4)
        self.assertEqual(rows[0]["maximum"], 0)
        with self.assertRaises(ValueError):
            combine(hits, self.columns[::-1], "content_pc")

    def test_no_withdrawal_without_exposure(self):
        for values in ([0, 1, 0, 1], [0, -1, 0, 0], [0, 1, 0, 0.5]):
            with self.assertRaises(ValueError):
                list(summarize("transfer", values, [0, 2, 0, 0]))
        with self.assertRaises(ValueError):
            list(summarize("early", [[0, 0, 0, 0]], [0, 2, 0, 0]))

    def test_gate_margins_and_zero_exposure_caption(self):
        name = "instance_pooled"
        stages = {}
        for key in (*STAGES, "content_path", "integrated"):
            count = 2 if key in STAGES else 1
            stages[key] = {k: {"W": 0 if k == "reprompt" else count} for k in BUCKETS}
        exposure = [2, 2, 2, 0, 0] * 2
        removed = [1, 1, 1, 0, 0] * 2
        extra = ("template_rotation", "dense_time")
        controls = {
            "columns": self.columns,
            "exposed": exposure,
            "fixed": {k: {"withdrawn": removed} for k in STATS},
            "random": {
                k: {"withdrawn": [removed] * DRAWS} for k in NAMES if k not in STATS and k not in extra
            },
        }
        other = {"exposed": [2, 2, 2, 0], "random": {k: [[1, 1, 1, 0]] * DRAWS for k in extra}}

        def records():
            return list(
                panel_rows(Path("holdout"), name, {"exposed_by_stage": stages}, controls, other)
            )

        result = records()
        self.assertEqual(len(result), (2 * len(NAMES) - len(extra)) * len(BUCKETS))
        self.assertEqual(latex(result, name).count(b"---"), len(NAMES))
        stages["integrated"]["clean"]["W"] = 2
        with self.assertRaises(ValueError):
            records()


if __name__ == "__main__":
    unittest.main()
