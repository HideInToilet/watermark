"""Independent accounting checks on the paper tables and the installable verifier."""

import csv
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from pilotbind.api import deployed_policy
from pilotbind.cli import info

ROOT = Path(__file__).resolve().parents[1]
SELECT = ROOT / "evidence" / "selection"
HOLD = ROOT / "evidence" / "holdout"
FIGURES = ROOT / "figures"


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class TestRelease(unittest.TestCase):
    def setUp(self):
        self.document = read(FIGURES / "decisions.json")
        self.selection = read(SELECT / "summary.json")
        self.check = read(HOLD / "summary.json")

    def test_same_method_from_source_to_receipt(self):
        name = self.selection["chosen"]
        self.assertEqual(self.document["profile"], name)
        self.assertEqual(self.check["chosen"], name)
        self.assertEqual(deployed_policy().instance_only, name.startswith("instance_"))
        self.assertEqual(read(HOLD / "cli.json")["method"], info())
        self.assertEqual(
            json.loads(json.dumps(deployed_policy().to_dict())), read(SELECT / "policy.json")
        )

    def test_fixed_selection_reuses_pixels_but_never_holdout_sources(self):
        by_arm = defaultdict(lambda: defaultdict(dict))
        for row in rows(SELECT / "queries.csv"):
            case = row["uid"], row["condition"]
            group = by_arm[row["arm"]][row["profile"]]
            self.assertNotIn(case, group)
            group[case] = row["query_hash"]
        self.assertEqual(set(by_arm), {"instance", "main"})
        sources = set()
        for profiles in by_arm.values():
            self.assertEqual(len(profiles), 2)
            a, b = profiles.values()
            self.assertEqual(a, b)
            self.assertEqual(len(a), 64 * 17)
            sources.update(uid for uid, _ in a)
        self.assertEqual(len(sources), 64)
        held = rows(HOLD / "queries.csv")
        self.assertTrue(sources.isdisjoint(r["uid"] for r in held))
        self.assertEqual(len({(r["uid"], r["condition"]) for r in held}), 32 * 17)

    def test_unconditional_queries_and_per_source_risk(self):
        totals = defaultdict(Counter)
        passed = set()
        release_counts = Counter()
        for r in rows(HOLD / "queries.csv"):
            condition = r["condition"]
            verdict = r["integrated"]
            if condition.startswith("reprompt_"):
                label = "_".join(condition.split("_")[:2])
                if verdict == "W":
                    passed.add(r["uid"])
            elif condition in ("clean", "regen06"):
                label = condition
            else:
                label = "edits"
            release_counts[r["uid"]] += 1
            totals[label][verdict] += 1
        self.assertEqual(len(release_counts), 32)
        self.assertEqual(set(release_counts.values()), {17})
        self.assertEqual(len(passed), self.document["affected_sources"])
        self.assertEqual(len(passed), self.check["method"]["accepted_sources"])
        natural = rows(HOLD / "natural.csv")
        self.assertEqual(len(natural), 900)
        self.assertEqual(len({r["position"] for r in natural}), 900)
        totals["natural"].update(r["verdict"] for r in natural)
        self.assertEqual(set(totals), set(self.document["holdout"]))
        for label, states in totals.items():
            self.assertTrue(set(states) <= set("WFUN"))
            recorded = self.document["holdout"][label]
            self.assertEqual(sum(states.values()), recorded["n"])
            for symbol in "WFUN":
                self.assertEqual(states[symbol], recorded[symbol])

    def test_trajectory_cases_match_the_accepted_subset(self):
        data = rows(FIGURES / "trajectory_cases.csv")
        labels = rows(FIGURES / "accepted_reprompts.csv")
        for panel, folder in (("selection", SELECT), ("holdout", HOLD)):
            name = self.document["profile"]
            cases = {
                (r["uid"], r["condition"]): r
                for r in rows(folder / "queries.csv")
                if r.get("profile", name) == name and r["content_pc"] == "W"
            }
            checks = {(r["uid"], r["condition"]): r for r in data if r["panel"] == panel}
            self.assertEqual(checks.keys(), cases.keys())
            remaining = set()
            for key, r in checks.items():
                self.assertEqual(r["transfer_withdrawn"] == "1", cases[key]["integrated"] != "W")
                if key[1].startswith("reprompt_") and r["transfer_withdrawn"] == "0":
                    remaining.add(key)
            self.assertEqual(
                remaining, {(r["uid"], r["condition"]) for r in labels if r["panel"] == panel}
            )

    def test_quality_uses_the_registered_draft_and_release(self):
        table = rows(ROOT / "evidence/quality/pairs.csv")
        self.assertEqual(len(table), 128)
        paired = defaultdict(list)
        for r in table:
            paired[r["uid"]].append(r["draft"])
        self.assertEqual(len(paired), 64)
        self.assertTrue(all(len(x) == 2 and x[0] == x[1] for x in paired.values()))
        measured = {(r["arm"], r["uid"], r["release"]) for r in table}
        registered = {
            (r["arm"], r["uid"], r["query_hash"])
            for r in rows(SELECT / "queries.csv")
            if r["condition"] == "clean"
        }
        self.assertEqual(len(measured), 128)
        self.assertEqual(measured, registered)


if __name__ == "__main__":
    unittest.main()
