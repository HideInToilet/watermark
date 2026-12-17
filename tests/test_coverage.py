import json
import tempfile
import unittest
from pathlib import Path

from experiments.coverage import (
    LEVELS,
    POLICY,
    SELECTED_POLICY,
    SELECTED_START,
    run_batched,
)
from pilotbind.decision import Policy


class TestCoverage(unittest.TestCase):
    def test_selected_boundary_and_disjoint_keys(self):
        self.assertGreaterEqual(SELECTED_START, 8)
        for selected, path, first in [(True, SELECTED_POLICY, SELECTED_START), (False, POLICY, 0)]:
            with self.subTest(selected=selected):
                target = Policy.load(path).pooled_min
                panel = run_batched(1, 1, 1, selected=selected)
                self.assertEqual(len(panel["results"]), 2 * len(LEVELS))
                for r in panel["results"]:
                    self.assertEqual(r["key"], first)
                    self.assertEqual(sum(r["outcomes"].values()), 1)
                    if r["case"] == "boundary":
                        for truth in r["truth"].values():
                            self.assertAlmostEqual(truth, target)

    def test_changed_checkpoint_is_not_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            first = run_batched(1, 1, 1, folder, selected=True)
            second = run_batched(1, 1, 1, folder, selected=True)
            self.assertEqual(first["results"], second["results"])
            file = next(folder.glob("key-*.json"))
            doc = json.loads(file.read_bytes())
            doc["block"]["results"][0]["trials"] += 1
            file.write_bytes(json.dumps(doc).encode())
            with self.assertRaises(ValueError):
                run_batched(1, 1, 1, folder, selected=True)


if __name__ == "__main__":
    unittest.main()
