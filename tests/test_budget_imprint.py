"""The paired Imprint panel has no per-detector information in the solver inputs."""

import inspect
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.budget import imprint
from experiments.budget.panel import public
from experiments.sd21.protocol import digest


class TestImprint(unittest.TestCase):
    def test_registered_coverage_and_carriers(self):
        cases = imprint.plan()["positions"]
        table = public()
        self.assertEqual(len(cases), 16)
        self.assertEqual(len({j for _, j in cases}), 16)
        self.assertEqual(len({i for i, _ in cases}), 16)
        self.assertEqual(sum(table["test"][i]["dataset"] == "SDP" for i, _ in cases), 8)
        for i, j in cases:
            self.assertEqual(table["negative"][j]["dataset"], "natural")
            self.assertEqual(table["negative"][j]["key"], table["test"][i]["key"])
        with self.assertRaises(ValueError):
            imprint.indices(4)
        self.assertEqual(
            tuple(inspect.signature(imprint.PublishedImprint.generate).parameters),
            ("self", "references", "covers"),
        )

    def test_query_digest_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.npz"
            x = np.zeros((4, 512, 512, 3), np.uint8)
            pics = [Image.fromarray(row) for row in x]
            data = {
                "images": x,
                "inputs": digest({"a": 1}),
                "steps": 50,
                "time": 1.0,
                "pixels": imprint.pixel_digest(pics),
            }
            np.savez(path, **data)
            self.assertEqual(len(imprint.restored(path, {"a": 1})[0]), 4)
            with self.assertRaises(ValueError):
                imprint.restored(path, {"a": 2})
            for k, v in (("steps", 10), ("images", x + 1)):
                np.savez(path, **{**data, k: v})
                with self.assertRaises(ValueError):
                    imprint.restored(path, {"a": 1})

    def test_sum_of_per_sample_losses(self):
        # Differentiating per image gives the same normalization as the scalar objective.
        z = np.arange(24, dtype=float).reshape(4, 2, 3)
        y = np.flip(z, axis=0)

        def per_image(a):
            return np.sum(np.mean((a - y) ** 2, axis=(1, 2)))

        for i in range(len(z)):
            d = np.zeros_like(z)
            d[i, 1, 2] = 1e-3
            grad = (per_image(z + d) - per_image(z - d)) / (2e-3)
            self.assertAlmostEqual(grad, 2 * (z[i, 1, 2] - y[i, 1, 2]) / z[i].size)


if __name__ == "__main__":
    unittest.main()
