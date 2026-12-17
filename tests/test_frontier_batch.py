"""Finite remote batch, stage barriers and shared-cache dependency checks."""

import argparse
import io
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from experiments.frontier import batch, sensitivity, study
from experiments.frontier.suite import (
    DERIVED,
    FAMILY,
    GS_FOCUS,
    LARGE,
    load,
    origin,
    size,
    tasks_for,
)


class Parsed(Exception):
    pass


class TestPlan(unittest.TestCase):
    def setUp(self):
        self.work = Path("runs/frontier")
        self.plan = batch.build(self.work)

    def test_each_segment_is_parseable(self):
        original = argparse.ArgumentParser.parse_args

        def validated(parser):
            original(parser)
            raise Parsed()

        for t in self.plan.values():
            module = import_module("experiments.frontier." + t.module)
            with (
                self.subTest(label=t.label),
                patch("sys.argv", [t.module, *t.args]),
                patch.object(argparse.ArgumentParser, "parse_args", validated),
                self.assertRaises(Parsed),
            ):
                module.main()

    def test_each_measurement_is_scheduled_once(self):
        cal, nulls, emitted, shared = Counter(), Counter(), Counter(), Counter()
        ancestors = {}
        for label, t in self.plan.items():
            previous = set(t.needs)
            for d in t.needs:
                previous.update(ancestors[d])
            ancestors[label] = previous
            if t.module == "sensitivity":
                if t.args[1] == "invert":
                    shared[t.args[2]] += 1
                if t.args[1] == "read":
                    self.assertIn("vae_" + origin(t.args[2]), previous)
                continue
            if t.module != "study":
                continue
            action = t.args[1]
            if action == "score_gspp_controls":
                self.assertFalse(t.gpu)
                continue
            if action.startswith("finalize"):
                for k in study.GROUPS[label.removeprefix("points_")]:
                    self.assertIn("cal_" + k, previous)
                continue
            m = t.args[2]
            if action == "calibrate":
                if m == "gspp":
                    self.assertIn("gspp_controls", previous)
                if FAMILY[m] == "eigen":
                    self.assertIn("fit_receiver", previous)
                cal[m] += 1
                if m in DERIVED:
                    self.assertIn("cal_" + origin(m), previous)
                continue
            self.assertIn("points_" + study.group_for([m]), previous)
            if action in ("evaluate", "null_test"):
                nulls[m] += 1
            if action in ("evaluate", "test"):
                a, b = (int(t.args[4]), int(t.args[6])) if action == "test" else (0, size(m))
                for pos in range(a, b):
                    emitted[m, pos] += 1
                if m in DERIVED:
                    self.assertIn("eval_" + origin(m), previous)
                if m not in GS_FOCUS:
                    self.assertTrue(set(self.plan["archive_gspp"].needs) <= previous)
        self.assertEqual(cal, Counter(FAMILY.keys()))
        self.assertEqual(nulls, cal)
        self.assertEqual(shared, Counter(sensitivity.EMITTERS))
        self.assertEqual(emitted, Counter((m, i) for m in FAMILY for i in range(size(m))))
        self.assertEqual(len(emitted), 10600)
        self.assertEqual({m for m in FAMILY if size(m) == 500}, set(LARGE))
        self.assertEqual(len(study.GROUPS["gspp"]), 7)

    def test_independent_branches(self):
        ready, _ = batch.task_state(self.plan, set(), {}, {})
        self.assertEqual(
            set(ready), {"gspp_controls", "cal_gspp_s", "cal_tripwire_gspp", "cal_pilotbind_gspp"}
        )
        ready, blocked = batch.task_state(self.plan, set(), {"cal_law"}, {})
        self.assertIn("check_full", blocked)
        self.assertNotIn("check_large", blocked)
        self.assertNotIn("check_gspp", blocked)
        self.assertIn("check_vae", blocked)
        self.assertEqual(study.group_for(["gspp", "seal"]), "large")
        self.assertEqual(study.group_for(["gspp", "prc"]), "full")
        with self.assertRaises(ValueError):
            study.group_for(["unknown"])

    def test_interruption_and_lock_scope(self):
        # Exercise scheduling and recovery with numerical stand-ins for four processes.
        attempts = Counter()

        class Finished:
            pid = 500

            def __init__(self, args, **kwargs):
                self.label = args[-1]
                attempts[self.label] += 1

            def poll(self):
                if self.label == "b" and attempts["b"] < 3:
                    return 1
                return 0

        plan = {
            k: batch.Task(k, "run", (k,), deps, gpu)
            for k, deps, gpu in [
                ("a", (), True),
                ("b", (), True),
                ("c", ("a",), False),
                ("d", ("a", "b"), True),
            ]
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(batch.subprocess, "Popen", Finished),
            patch.object(batch, "idle", return_value=True),
            patch.object(batch.time, "sleep"),
            redirect_stdout(io.StringIO()),
        ):
            work = Path(tmp)
            root = work / "batch"
            root.mkdir()
            devices = ["one", "two"]
            with (root / "writer.lock").open("ab") as handle:
                self.assertEqual(batch.schedule(work, devices, plan, "one", handle), 1)
                self.assertEqual(load(root / "status.json")["blocked"], ["d"])
                self.assertEqual(batch.schedule(work, devices, plan, "one", handle), 0)
                self.assertEqual(batch.schedule(work, devices, plan, "one", handle), 0)
                self.assertEqual(load(root / "status.json")["status"], "complete")
                with self.assertRaises(ValueError):
                    batch.schedule(work, devices, plan, "changed", handle)
            self.assertEqual(attempts, Counter(a=1, b=3, c=1, d=1))

    def test_paired_vae_readout(self):
        method = "gspp"
        examples = [
            {
                "position": r["position"],
                "task": task,
                "query": str(r["position"]),
                "raw": {"matches": 168, "index_hat": r["issue"]},
            }
            for _, rows in sensitivity.blocks(method)
            for task in tasks_for(method, "test")
            for r in rows
        ]
        changed = [dict(item) for item in examples]
        changed[0]["raw"] = {"matches": 165, "index_hat": 9}
        p = {"native": None, "matched": {"minimum_matches": 160}}
        table = list(sensitivity.paired_table(method, p, examples, changed))
        result = {r["mode"]: r for r in table if r["task"] == "clean"}
        self.assertEqual(result["native"]["lost_W"], 1)
        self.assertEqual(result["matched"]["lost_W"], 0)
        self.assertEqual(result["matched"]["after_W_correct"], 7)
        changed[-1]["query"] = "changed"
        with self.assertRaises(ValueError):
            list(sensitivity.paired_table(method, p, examples, changed))


if __name__ == "__main__":
    unittest.main()
