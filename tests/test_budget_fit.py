"""The earlier key blocks stay together, including both variants of a source."""

import unittest
from unittest.mock import patch

import numpy as np

from experiments.budget import response_fit as fit
from experiments.frontier import suite
from pilotbind.lite.response import WIDTH


class TestHistoricalFit(unittest.TestCase):
    @staticmethod
    def fake():
        blocks = []
        for m in fit.HISTORY:
            for i in range(0, 100, 20):
                z = [[0.8 if t in suite.BENIGN else 0.1] * WIDTH for t in suite.QUERY]
                blocks.append({"method": m, "first": i, "batches": ["0" * 64] * 5, "data": [z] * 20})
        return {"study": fit.REFERENCE, "tasks": list(suite.QUERY), "blocks": blocks}

    @patch.object(fit, "N", 100)
    def test_paired_keys(self):
        sample = self.fake()
        x, y, usable, fold = fit.unpack(sample)
        self.assertTrue(np.array_equal(*np.split(fold, 2)))
        self.assertEqual(np.bincount(fold).tolist(), [320] * 5)
        self.assertEqual(x.shape, (1600, WIDTH))
        self.assertTrue(np.all(usable))
        self.assertEqual(int(y.sum()), 1200)
        result = fit.train(sample)
        model = fit.model_from_dict(result["model"])
        self.assertGreater(model.margin(x[0]), 0)
        self.assertLess(model.margin(x[6]), 0)
        self.assertEqual(result["development"]["response35"]["pilotbind"]["all_safe"], 100)
        sample["study"] = "unknown"
        with self.assertRaises(ValueError):
            fit.unpack(sample)

    @patch.object(fit, "N", 100)
    def test_strict_coverage(self):
        dataset = self.fake()
        dataset["blocks"][0]["data"][0] = [None] * 8
        self.assertEqual(fit.train(dataset)["eligible"], 1592)
        dataset["blocks"][0]["data"][0] = [None] * 7
        with self.assertRaises(ValueError):
            fit.unpack(dataset)
        with self.assertRaises(ValueError):
            fit.extract_key((None, "pilotbind_lite", 0))

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            fit.fit(np.ones((5, WIDTH)), np.ones(5, bool), "b" * 64)
        with self.assertRaises(ValueError):
            fit.model_from_dict({})


if __name__ == "__main__":
    unittest.main()
