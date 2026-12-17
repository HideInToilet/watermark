"""Reference-vector and pool checks for the black-box semantic detector."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.frontier import pools
from experiments.frontier import semantic as sem


class TestSemantic(unittest.TestCase):
    def test_keyed_region_scores(self):
        # Values from the published score_code routine for known message bits.
        for text, expected in (
            ("0101", 0.007477736901992438),
            ("01010101", 0.8193692011582951),
            ("010101010101", 0.8834796021010243),
        ):
            self.assertEqual(sem.score(bytes(range(32)), list(map(int, text))), expected)
        with self.assertRaises(ValueError):
            sem.score(bytes(31), [0])

    def test_boundary_neighborhoods(self):
        row = {
            "center": 0.12,
            "neighbors": [0.26, 0.7, 0.91, 0.04],
            "margins": [0.01, 0.03, 0.04, 0.02],
        }
        self.assertEqual(sem.measure("semantic8", row, 0.0), 0.12)
        self.assertEqual(sem.measure("semantic8", row, 0.03), 0.7)
        self.assertEqual(sem.measure("semantic8", row, 0.04), 0.91)
        with self.assertRaises(ValueError):
            sem.measure("semantic16", row, 0.02)

    def test_disjoint_thresholds_and_ties(self):
        for method, (n, m, a) in sem.SETTINGS.items():
            key = b"t" * 32
            rng = np.random.default_rng(107)
            x = rng.normal(size=(1080, 256))
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            before = x.copy()
            i = sem.select(method, key, 1, x[:n])
            self.assertTrue(0 <= i < n)
            self.assertEqual(i, sem.select(method, key, 1, x[:n]))
            values = [sem.read(method, key, el) for el in x]
            np.testing.assert_array_equal(before, x)
            clean = [dict(r, _task="clean") for r in values[:80]]
            for native, limit in [(False, 5), (True, 10)]:
                rule = sem.calibrate(method, values[80:], clean, native=native)
                self.assertEqual(sum(min(r["margins"]) <= rule["delta"] for r in clean), round(a * 80))
                self.assertLessEqual(
                    sum(sem.classify(method, r, rule) == "W" for r in values[80:]), limit
                )
            with self.assertRaises(ValueError):
                sem.calibrate(method, values[80:], clean[:-1])

    def test_cached_draw_has_fixed_order(self):
        class Render:
            def generate(self, prompts, z):
                return [Image.new("RGB", (512, 512), (13, 12, 1)) for _ in z]

        rows = [
            {"phase": "dev", "seed": i, "text": "garden", "position": i, "sha256": str(i)}
            for i in range(4)
        ]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertEqual(pools.seeds(rows, 0), list(range(4)))
            self.assertNotEqual(pools.seeds(rows, 1), pools.seeds(rows, 2))
            pools.sample(Render(), root, rows, 0)
            result, _ = pools.sample(None, root, rows, 0)
            self.assertEqual(len(result), 4)
            rows[1]["seed"] = 42
            with self.assertRaises(ValueError):
                pools.sample(None, root, rows, 0)


if __name__ == "__main__":
    unittest.main()
