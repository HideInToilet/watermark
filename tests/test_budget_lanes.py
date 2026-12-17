"""The methods share a device per source, with a separate full negative bank."""

import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.budget import lanes
from experiments.budget.protocol import ARMS, EXTERNAL


class TestLanes(unittest.TestCase):
    def test_exhaustive_without_duplicates(self):
        controls = []
        records = []
        for i, (lo, hi) in enumerate(lanes.RANGES):
            self.assertEqual((lo % 20, hi % 20), (0, 0))
            controls.extend(lanes.segment("controls", i))
            for step in ("early", "late", "lite"):
                for method in lanes.segment(step, i):
                    records.extend((method, j) for j in range(lo, hi))
        self.assertCountEqual(controls, ARMS)
        self.assertCountEqual(records, [(m, j) for m in ARMS for j in range(500)])
        with self.assertRaises(ValueError):
            lanes.segment("early", -1)

    def test_external_block_shares_device_assignment(self):
        for lane in range(len(lanes.RANGES)):
            external = lanes.segment("external", lane)
            self.assertCountEqual(external, EXTERNAL)
            history = lanes.segment("prior", lane)
            self.assertCountEqual(external + history + lanes.segment("lite", lane), ARMS)

    def test_read_only_recovery(self):
        rows = [{"position": i} for i in range(8)]
        args = (Path("."), "gspp_s", rows, False, "GPU-test")
        with (
            patch.object(lanes, "score_file") as loc,
            patch.object(lanes, "load"),
            patch.object(lanes, "validate") as validate,
        ):
            loc.return_value.exists.return_value = True
            validate.return_value = {"device": {"gpu": "GPU-test"}}
            self.assertEqual(lanes.completed(*args), 8)
            validate.return_value = {"device": {"gpu": "GPU-changed"}}
            with self.assertRaises(ValueError):
                lanes.completed(*args)
            validate.return_value = {"device": {"gpu": "GPU-test"}, "reused_render": "prior"}
            with self.assertRaises(ValueError):
                lanes.completed(*args)
            loc.return_value.exists.return_value = False
            self.assertEqual(lanes.completed(*args), 0)


if __name__ == "__main__":
    unittest.main()
