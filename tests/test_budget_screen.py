"""Study selection is limited to two disjoint development cohorts."""

from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import patch

from experiments.budget import screen
from experiments.budget.engine import CONDITIONS
from experiments.frontier.suite import ATTACKS, BENIGN


def result(name="fast", *, correct=79, leak=0, wrong=0, issue=2.5, edits=399):
    return {
        "name": name,
        "wrong_id": wrong,
        "guided": 70,
        "issue": issue,
        "verify": 0.51,
        "response35": {
            "all_safe": correct,
            "clean": 80,
            "edits": edits,
            "rewrites": leak,
            "wrong_key": 0,
        },
    }


class TestScreen(unittest.TestCase):
    def test_preserve_generation(self):
        self.assertEqual(len(screen.DEV), len(set(screen.DEV)))
        for name in screen.DEV:
            label, candidate = screen.bind(name)
            self.assertEqual(label, "response_" + name)
            self.assertEqual(candidate.steps, 20)
            self.assertLessEqual(candidate.recipe.steps, 100)
        for name in ("pilotbind_lite", "pilotbind", "test", "pair20_d16"):
            with self.assertRaises(ValueError):
                screen.bind(name)
        new = replace(screen.OPTIONS["response_pair20"], steps=24)
        with patch.dict(screen.OPTIONS, {"response_pair20": new}), self.assertRaises(ValueError):
            screen.bind("pair20")

    def test_joint_success_and_separate_leaks(self):
        good = {t: set(range(5)) if t in BENIGN else set() for t in CONDITIONS}
        good[ATTACKS[0]].add(2)
        good[ATTACKS[1]].add(2)
        good[BENIGN[1]].remove(1)
        good["wrong_key"].add(3)
        self.assertEqual(
            screen.counts(good),
            {"all_safe": 3, "clean": 5, "edits": 24, "rewrites": 2, "wrong_key": 1},
        )

    def test_joint_then_risk_then_utility_then_compute(self):
        for inferior in (
            result("slow", issue=3.0),
            result("missed", edits=397, issue=2),
            result("risky", leak=1, edits=400, issue=2),
            result("less", correct=78, issue=2),
        ):
            self.assertEqual(screen.winner([inferior, result()]), "fast")
            self.assertEqual(screen.winner([result(), inferior]), "fast")
        perfect = result("thorough", correct=80, issue=3.45, edits=400)
        self.assertEqual(screen.winner([result(), perfect]), "thorough")
        wrong_key = result()
        wrong_key["response35"]["wrong_key"] = 1
        self.assertIsNone(screen.winner([wrong_key, result(wrong=1), result(issue=3.65)]))
        self.assertIsNone(screen.winner([{**result(), "verify": 1.1}]))


if __name__ == "__main__":
    unittest.main()
