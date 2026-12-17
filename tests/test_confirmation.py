import copy
import unittest
from dataclasses import replace

import numpy as np

from experiments.confirm.analysis import MEASURES, compare, vectors
from experiments.confirm.panels import holdout_table, photos
from experiments.confirm.run import CONDITIONS, REPLACEMENT, table
from experiments.confirm.selection import profiles, select
from experiments.sd21.archive import calibration
from experiments.sd21.protocol import CAL, source_table
from pilotbind.blind import Observation
from pilotbind.decision import decide, pilot_failure


class TestPanels(unittest.TestCase):
    def test_inputs_disjoint(self):
        tables = source_table(), table(), holdout_table()
        all_rows = [r for groups in tables for group in groups.values() for r in group]
        self.assertEqual(len(all_rows), 68 + 256 + 128)
        self.assertEqual(len({r["uid"] for r in all_rows}), len(all_rows))
        self.assertEqual(len({r["sha256"] for r in all_rows}), len(all_rows))
        self.assertEqual(len(photos()), 900)
        self.assertEqual(len(CONDITIONS), 17)
        self.assertEqual(len(REPLACEMENT), 6)

    def test_thresholds_per_condition(self):
        rows, _ = calibration()
        candidates = profiles(rows)
        self.assertEqual(len(candidates), 4)
        for arm, records in rows.items():
            p = candidates[f"{arm}_by_edit"]
            original = candidates[f"{arm}_pooled"]
            self.assertLessEqual(p.pooled_min, original.pooled_min)
            self.assertEqual(
                (p.cosine_max, p.bit_max, p.distance_max, p.center),
                (original.cosine_max, original.bit_max, original.distance_max, original.center),
            )
            for condition in CAL:
                values = []
                for r in records:
                    if r["condition"] != condition:
                        continue
                    obs = Observation.parse(r["observation"])
                    if obs.status != "decoded" or pilot_failure(obs.reading):
                        continue
                    s = obs.reading.scores
                    if not p.instance_only and (s["sscd"] < p.sscd_min or s["phys_lf"] < p.phys_min):
                        continue
                    values.append(s["pooled"])
                    self.assertEqual(
                        decide(obs, p).accepted, decide(obs, replace(p, content_z=0.0)).accepted
                    )
                self.assertGreaterEqual(
                    np.mean(np.array(values) >= p.pooled_min), 0.95 if condition == "clean" else 0.9
                )


class TestSelection(unittest.TestCase):
    @staticmethod
    def choices():
        item = {
            "clean": {"n": 64, "W": 61, "F": 0},
            "edits": {"n": 576, "W": 461, "F": 11},
            "reprompt": {"n": 384, "W": 3},
            "accepted_sources": 2,
        }
        return {
            name: copy.deepcopy(item)
            for name in ("main_pooled", "instance_pooled", "main_by_edit", "instance_by_edit")
        }

    def test_priorities_and_constraints(self):
        candidates = self.choices()
        self.assertEqual(select(candidates), "instance_pooled")
        candidates["main_by_edit"]["accepted_sources"] = 1
        self.assertEqual(select(candidates), "main_by_edit")
        candidates["main_by_edit"]["edits"]["W"] = 460
        self.assertEqual(select(candidates), "instance_pooled")
        candidates["instance_by_edit"]["reprompt"]["W"] = 2
        self.assertEqual(select(candidates), "instance_by_edit")
        candidates["instance_by_edit"]["clean"]["F"] = 1
        candidates["main_pooled"]["edits"]["W"] = 462
        self.assertEqual(select(candidates), "main_pooled")
        for v in candidates.values():
            v["clean"]["W"] = 60
        self.assertIsNone(select(candidates))
        candidates["main_pooled"]["reprompt"]["n"] -= 1
        with self.assertRaises(ValueError):
            select(candidates)

    def test_six_trials_count_as_one_affected_source(self):
        records = [
            {
                "condition": c,
                "position": i,
                "integrated": "W" if i == 1 or c not in REPLACEMENT else "U",
            }
            for i in range(4)
            for c in CONDITIONS
        ]
        x = vectors(records)
        self.assertEqual(x.shape, (4, len(MEASURES)))
        self.assertEqual(x[:, -1].sum(), 1)
        self.assertEqual(x[1, MEASURES.index("reprompt_W")], 1.0)
        for rows in (records[:-1], records[::-1]):
            with self.assertRaises(ValueError):
                vectors(rows)

    def test_resample_whole_keys(self):
        a = np.zeros((64, len(MEASURES)))
        b = a.copy()
        a[:4, 0] = 1.0
        result = compare(a, b)["clean_W"]
        self.assertEqual(result["higher"], 4)
        self.assertEqual(result["difference"], 1 / 16)
        self.assertEqual(result["key_differences"], [1.0] + [0.0] * 15)
        self.assertEqual(result["interval"], [0.0, 3 / 16])
