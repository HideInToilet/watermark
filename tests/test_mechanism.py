import unittest

import numpy as np

from experiments.mechanism import DRAWS, explain, joint


class TestMechanism(unittest.TestCase):
    def test_loss_and_detection_stay_paired(self):
        values = np.zeros((DRAWS, 4), dtype=int)
        values[:4] = [[0, 0, 0, 1], [0, 2, 0, 1], [1, 3, 1, 2], [1, 0, 0, 0]]
        result = joint(values, [8, 8, 8, 2], 2)
        self.assertEqual(result["any"], 3)
        self.assertEqual(result["all"], 1)
        self.assertEqual(result["any_with_zero_loss"], 1)
        self.assertEqual(result["any_within_deployed_loss"], 2)
        self.assertEqual(result["median_loss_given_any"], 2.0)
        with self.assertRaises(ValueError):
            joint(values, [8, 8, 8, 1], 2)

    def test_no_forgery_at_risk(self):
        result = joint(np.zeros((DRAWS, 4), dtype=int), [8, 8, 8, 0], 2)
        self.assertIsNone(result["all"])
        self.assertEqual(result["any"], 0)
        self.assertIsNone(result["median_loss_given_any"])

    def test_reference_never_changes_the_recorded_result(self):
        row = {
            "uid": "1",
            "condition": "reprompt_sd15_0",
            "correct_index": "True",
            "score_pooled": "0.6",
            "label_pooled": "0.5",
            "distance": "0.4",
        }
        check = explain(row, {"pooled": 0.55})
        self.assertEqual(check["reference_below"], "pooled")
        self.assertFalse(check["reference_passes_floors"])
        self.assertTrue(explain(row, {"pooled": 0.5})["reference_passes_floors"])
        self.assertEqual(row["score_pooled"], "0.6")
        with self.assertRaises(ValueError):
            explain(row, {"pooled": 0.7})


if __name__ == "__main__":
    unittest.main()
