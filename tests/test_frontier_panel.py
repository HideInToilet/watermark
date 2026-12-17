"""Paired panel checks with synthetic observations, including restored checkpoints."""

import copy
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.frontier.controls import pixel_digest, unmarked
from experiments.frontier.inputs import PANEL_SHA, panel, prompts
from experiments.frontier.points import choose, verify
from experiments.frontier.run import cache, measure, read_cache
from experiments.frontier.suite import (
    DERIVED,
    FAMILY,
    GS_FOCUS,
    QUERY,
    family,
    issuer_key,
    load,
    make_record,
    save_once,
    validate_record,
)
from experiments.sd21.protocol import digest
from pilotbind.trajectory import STEPS


class TestPanel(unittest.TestCase):
    def test_fixed_panel_domains(self):
        data = panel()
        self.assertEqual(
            [len(data[k]) for k in ("dev", "cal", "test", "null_cal", "null_test")],
            [32, 80, 200, 1000, 1000],
        )
        for phase, blocks in (("dev", 2), ("cal", 4), ("test", 10)):
            self.assertEqual(len({r["key"] for r in data[phase]}), blocks)
            for row in data[phase]:
                self.assertNotEqual(
                    issuer_key("pilotbind", row), issuer_key("pilotbind", row, wrong=True)
                )
                self.assertEqual(issuer_key("gspp", row), issuer_key("gcos_gspp", row))
                self.assertEqual(issuer_key("pilotbind", row), issuer_key("pilotbind_2p", row))
        self.assertEqual(len(PANEL_SHA), 64)
        self.assertEqual(len(FAMILY), len(set(FAMILY)))
        for m in FAMILY:
            self.assertIn(m, family(m).METHODS)
            if m in DERIVED:
                self.assertEqual(
                    issuer_key(m, data["test"][0]), issuer_key(DERIVED[m], data["test"][0])
                )
        keys = {issuer_key(m, data["test"][0]) for m in GS_FOCUS}
        self.assertEqual(len(keys), 1)
        self.assertNotIn(issuer_key("pilotbind", data["test"][0]), keys)
        self.assertNotIn(issuer_key("gs", data["test"][0]), keys)
        self.assertEqual(issuer_key("gs", data["test"][0]), issuer_key("gs_s", data["test"][0]))
        for split in ["null_cal", "null_test"]:
            counts = Counter(issuer_key("gs", row) for row in data[split])
            self.assertEqual(sorted(counts.values()), [100] * 10)
            self.assertEqual(
                {issuer_key("gs", r) for r in data["test"]} == set(counts), split == "null_test"
            )
        np.testing.assert_array_equal(unmarked(1), unmarked(1))
        self.assertFalse(np.array_equal(unmarked(1), unmarked(2)))
        row = copy.deepcopy(data["dev"])
        row[0]["text"] = "unexpected"
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "prompts.json"
            f.write_text(json.dumps({**data, "dev": row}), encoding="utf-8")
            with self.assertRaises(ValueError):
                prompts(Path(tmp), "dev")

    def test_query_hashes_and_resume(self):
        im = Image.new("RGB", (512, 512), (45, 55, 15))
        t = {i: unmarked(i) for i in STEPS}
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "example.npz"
            cache(f, "bound", [im], [t])
            images, paths = read_cache(f, "bound")
            self.assertEqual(pixel_digest(images), pixel_digest([im]))
            np.testing.assert_array_equal(paths[0][50], t[50])
            with self.assertRaises(ValueError):
                read_cache(f, "changed")

            class Blind:
                def score(self, images, traces, keys):
                    self.count = len(keys)
                    return [{"matches": 128} for _ in keys]

            rows = panel()["dev"][:1]
            scores = [
                measure(Blind(), images, paths, [bytes(32)], [0], task)[0]
                for task in (*QUERY, "wrong_key")
            ]
            r = make_record("gs", rows, scores, "bound", {})
            out = Path(tmp) / "x.json.gz"
            save_once(out, r)
            self.assertEqual(validate_record(load(out), "gs", rows, "bound"), scores)
            with self.assertRaises(FileExistsError):
                save_once(out, r)
            r["scores"][-1]["query"] = "f" * 64
            with self.assertRaises(ValueError):
                validate_record(r, "gs", rows, "bound")
            r = make_record("gs", rows, scores, "bound", {})
            with self.assertRaises(ValueError):
                validate_record(r, "gs", rows, "bound")
            r = make_record("gs", rows, scores[:-1], "bound", {})
            with self.assertRaises(ValueError):
                validate_record(r, "gs", rows, "bound")

    def test_no_cutoff_peeking(self):
        values = [{"position": i, "task": "unmarked", "raw": {"matches": i % 145}} for i in range(1000)]
        spec = {"signature": "p", **choose("gs", values)}
        spec["digest"] = digest(spec)
        self.assertTrue(verify(spec, "gs", "p")["within_cap"])
        self.assertLessEqual(spec["null_counts"]["matched"]["pass"], 5)
        with self.assertRaises(ValueError):
            choose("gs", values[:-1])
        with self.assertRaises(ValueError):
            choose("gs", values, values)
        spec["matched"]["minimum_matches"] = 2
        with self.assertRaises(ValueError):
            verify(spec, "gs", "p")


if __name__ == "__main__":
    unittest.main()
