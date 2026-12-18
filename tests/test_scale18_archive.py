"""Verify the experiment snapshot using only the standard library."""

import csv
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments" / "scale18" / "server"
DATA = ROOT / "evidence" / "scale18"


def rows(stem):
    with (DATA / f"{stem}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class ScaleArchiveTests(unittest.TestCase):
    def test_server_files_have_their_original_digests(self):
        lines = (SOURCE / "sha256.txt").read_text(encoding="ascii").splitlines()
        actual = {
            name.name: hashlib.sha256(name.read_bytes()).hexdigest()
            for name in SOURCE.glob("*.py")
        }
        expected = {line[66:]: line[:64] for line in lines}
        self.assertEqual(len(expected), len(lines))
        self.assertIn("measure.py", expected)
        self.assertEqual(actual, expected)

    def test_source_counts_and_decisions(self):
        cases = rows("carrier_by_query")
        index = {(r["panel"], r["method"], r["task"]): r for r in cases}
        self.assertEqual(len(index), len(cases))
        for r in cases:
            self.assertEqual(sum(int(r[k]) for k in "WFUN"), int(r["n"]))
        for r in rows("carrier"):
            if r["readout"] != "label":
                continue
            for task, count in (("normal", 6), ("rewrite", 2)):
                entry = index[r["panel"], r["method"], task]
                self.assertEqual(int(entry["n"]), int(r["n"]) * count)
                self.assertEqual(entry["W"], r[task])

    def test_historical_subset(self):
        plan = json.loads((DATA / "paper_settings.json").read_bytes())
        self.assertEqual(plan["sample"], [i for i in range(500) if i % 20 < 8])
        records = rows("paper_prior_same_sources")
        values = {(r["method"], r["task"], r["domain"]): r for r in records}
        self.assertEqual(len(values), len(records))
        for (method, task, domain), record in values.items():
            if domain == "all":
                self.assertEqual(int(record["n"]), plan["n"])
                for key in ("n", "at_report", "at_paper", "changes"):
                    subtotal = sum(int(values[method, task, d][key]) for d in ("COCO", "SDP"))
                    self.assertEqual(int(record[key]), subtotal)


if __name__ == "__main__":
    unittest.main()
