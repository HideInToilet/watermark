import copy
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from experiments.sd21.archive import ARCHIVE, PIN, calibration, equivalent, validate
from experiments.sd21.calibrate import cutoff, fit
from experiments.sd21.prepare import prepare
from experiments.sd21.protocol import ARMS, blocks, digest, hash_bytes, source_table
from experiments.sd21.run import load_block, write_locked
from pilotbind.blind import Observation
from pilotbind.decision import F, Policy, U, decide


class TestProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.policy = calibration()

    def test_recalibration_and_package(self):
        for arm in ARMS:
            self.assertEqual(len(self.rows[arm]), 96)
            equivalent(fit(self.rows[arm][::-1], arm, escalation=False), self.policy[arm])
        public = Policy.load(Path(__file__).resolve().parents[1] / "pilotbind" / "policy.json")
        equivalent(public, fit(self.rows["main"], "main"))
        self.assertFalse(public.instance_only)
        self.assertTrue(self.policy["instance"].instance_only)

    def test_wrong_arm_missing_or_leaked_rows(self):
        rows = self.rows["main"]
        for altered in (
            rows[1:],
            [*rows[:-1], rows[0]],
            self.rows["instance"],
            [dict(rows[0], group="test"), *rows[1:]],
            [dict(rows[0], condition="reprompt_sd21"), *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                fit(altered, "main")

    def test_content_escalation_preserves_acceptance(self):
        for arm in ARMS:
            policy = fit(self.rows[arm], arm)
            count = 0
            for r in self.rows[arm]:
                obs = Observation.parse(r["observation"])
                nominal = decide(obs, self.policy[arm])
                revised = decide(obs, policy)
                self.assertEqual(nominal.accepted, revised.accepted)
                if nominal.verdict != revised.verdict:
                    self.assertEqual((nominal.verdict, revised.verdict), (F, U))
                    count += 1
            self.assertEqual(count, 5 if arm == "main" else 0)

    def test_retention_exact(self):
        self.assertEqual(cutoff(list(range(20)), 0.95), 1.0)
        self.assertEqual(cutoff(list(range(19)), 0.95), 0.0)
        self.assertEqual(cutoff(list(range(20)), 0.9), 2.0)
        with self.assertRaises(ValueError):
            cutoff([0.0, float("nan")], 0.9)

    def test_integrity_and_write_once(self):
        path = ARCHIVE / "calibration-00-main.json.gz"
        with self.assertRaises(ValueError):
            load_block(path, "0" * 64)
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "artifact.gz"
            doc = json.loads(gzip.decompress(path.read_bytes()))
            doc["rows"][0]["position"] = 50
            write_locked(dest, doc, compressed=True)
            with self.assertRaises(ValueError):
                load_block(dest, PIN)
            with self.assertRaises(FileExistsError):
                write_locked(dest, {}, compressed=True)
            self.assertNotEqual(doc["data"], digest(doc["rows"]))

    def test_reject_semantic_damage(self):
        block, idx = next(blocks("calibration"))
        table = source_table()["calibration"]
        rows = copy.deepcopy(self.rows["main"][:32])
        validate(rows, "calibration", block, idx, "main", table)
        rows[0]["observation"]["reading"]["scores"]["pooled"] += 0.1
        with self.assertRaises(ValueError):
            validate(rows, "calibration", block, idx, "main", table)

    def test_reconstruct_annotations(self):
        table = {"test": [{"uid": 823, "caption": 45, "dataset": "COCO", "sha256": hash_bytes(b"abc")}]}
        data = [{"image_id": 823, "id": 45, "caption": " abc \t"}]
        self.assertEqual(prepare(data, {}, table)["test"][0]["prompt"], "abc")
        for invalid in ([], data * 2, [{**data[0], "caption": "def"}]):
            with self.assertRaises(ValueError):
                prepare(invalid, {}, table)
