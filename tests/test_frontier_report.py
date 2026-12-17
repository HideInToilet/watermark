"""Numeric reporting invariants for the shared and extended paired cohorts."""

import unittest
from unittest.mock import patch

from experiments.frontier import archive, outcomes, report
from experiments.frontier.inference import CANDIDATE, GS_CANDIDATE
from experiments.frontier.suite import (
    DERIVED,
    FAMILY,
    GS_FOCUS,
    LARGE,
    QUERY,
    can_identify,
    can_report,
    origin,
    population,
    size,
    tasks_for,
)


def samples(m):
    for row in population(m, "test"):
        for task in tasks_for(m, "test"):
            hit = task not in {"wrong_key", "reprompt_sd21", "reprompt_sd15"}
            if row["position"] == 350 and task == "blur3" and m == "gspp":
                hit = False
            if row["position"] in (85, 154) and task == "reprompt_sd21" and m == "gspp":
                hit = True
            raw = {"index_hat": row["issue"] if can_identify(m) else None}
            yield {
                "position": row["position"],
                "task": task,
                "raw": raw,
                "label": "W" if hit else ("F" if can_report(m) else "N"),
            }


def negatives():
    return [
        {"position": i, "task": "unmarked", "raw": {}, "label": "W" if i in (4, 909) else "N"}
        for i in range(1000)
    ]


def fixture(m):
    step = {"read": 1.0, "generate": 2.0, "invert": 0.5}
    cost = {t: dict(step) for t in QUERY}
    if m.startswith("semantic"):
        cost["clean"].update(draws=report.renders(m), draw_seconds=5, select_seconds=0.25)
    cost["wall"] = 30.0
    body = {
        "point": {"native": None, "matched": {}, "within_cap": True},
        "test": list(samples(m)),
        "null_test": negatives(),
        "runtime": {"test": [cost] * (size(m) // 4), "null_test": [{"unmarked": step}] * 250},
    }
    if m not in DERIVED:
        body["quality"] = {
            (r["position"], r["task"]): {"source": 0.2, "target": 0.3, "clean_image": 0.7}
            for r in body["test"]
            if r["task"] in ("clean", "reprompt_sd21", "reprompt_sd15")
        }
    return body


def report_tables(methods=None):
    selected = FAMILY if methods is None else methods
    full = methods is None
    study = {m: fixture(m) for m in selected}
    unsigned = {(i, "clean"): {"source": 0.1, "target": 0.12, "clean_image": 1.0} for i in range(500)}
    group = "full" if full else "large" if methods == LARGE else "gspp"
    header = {"group": group, "test_peak": {m: [] for m in selected}}
    with patch.object(outcomes, "decision", side_effect=lambda m, row, p: row["label"]):
        return report.tables(study, unsigned if full else {}, header)


class TestReporting(unittest.TestCase):
    def test_registered_intersections(self):
        for n in (200, 500):
            self.assertEqual(len(outcomes.sources("COCO", n)[0]), n // 2)
            self.assertEqual(len(outcomes.sources("SDP", n)[0]), n // 2)
            self.assertEqual(len(outcomes.sources("no_aux_text", n)[0]), n - 2)
        self.assertEqual(outcomes.sources("common200", 500), outcomes.sources("all", 200))
        with self.assertRaises(ValueError):
            outcomes.sources("test-24", 200)

    def test_complete_tables(self):
        data = report_tables()
        for rows in data.values():
            self.assertEqual(len(report.encode(rows).splitlines()), len(rows) + 1)
        primary = [r for r in data["pairs"] if r["primary"]]
        self.assertEqual(sum(r["reference"] == CANDIDATE for r in primary), 140)
        self.assertEqual(sum(r["reference"] == GS_CANDIDATE for r in primary), 24)
        self.assertEqual(len(data["verdicts"]), 41)
        lookup = {
            (r["method"], r["task"], r["cohort"]): r for r in data["rates"] if r["mode"] == "matched"
        }
        self.assertEqual(lookup["gspp", "edits", "all"]["W_correct"], 2499)
        self.assertEqual(lookup["gspp", "edits", "common200"]["W"], 1000)
        self.assertEqual(lookup["gspp", "reprompt_sd21", "no_aux_text"]["W"], 0)
        self.assertEqual(lookup["gspp", "reprompt_sd21", "all"]["W"], 2)
        self.assertNotIn(("seal42", "wrong_key", "all"), lookup)
        self.assertIsNone(lookup["seal", "clean", "all"]["W_correct"])
        for r in primary:
            self.assertEqual(r["n_sources"], size(r["method"]))
            self.assertGreaterEqual(r["advantage"], 0)
        for row in data["blocks"]:
            if row["task"] == "unmarked":
                self.assertEqual(row["n"], 40 if size(row["method"]) == 500 else 100)
        costs = {r["method"]: r for r in data["cost"]}
        self.assertEqual(costs["pgid_gspp"]["issuer"], "gspp")
        self.assertEqual(costs["pilotbind"]["renders"], 5)
        self.assertEqual(costs["semantic32"]["issue_s"], 5.25 / 4)
        self.assertIsNone(costs["fari_tr"]["verify_s"])
        for row in data["alignment"]:
            self.assertAlmostEqual(row["mean_delta"], 0 if row["method"] == "unsigned" else 0.1)

    def test_stage_scope(self):
        data = report_tables(GS_FOCUS)
        self.assertEqual(len(data["verdicts"]), 6)
        self.assertNotIn("alignment", data)
        self.assertEqual({r["method"] for r in data["rates"] if r["mode"] == "ideal"}, set(GS_FOCUS))
        self.assertEqual(sum(r["primary"] for r in data["pairs"]), 24)

    def test_intermediate_panel_reports_descriptive_differences(self):
        data = report_tables(LARGE)
        focus = [r for r in data["pairs"] if r["primary"]]
        self.assertEqual(len(focus), 24)
        self.assertEqual({r["reference"] for r in focus}, {GS_CANDIDATE})
        large = [r for r in data["pairs"] if r["reference"] == CANDIDATE]
        self.assertTrue(any(r["method"] == "seal" for r in large))
        self.assertTrue(all(r["holm_p"] is None for r in large))

    def test_reuse_requires_matching_evidence(self):
        row = {"position": 1, "task": "clean", "query": "x", "trace": "y", "raw": {"index_hat": 9}}
        for method in DERIVED:
            self.assertEqual(size(method), size(origin(method)))
            with self.assertRaises(ValueError):
                archive.compare_shared([row], [{**row, "trace": "z"}], method)
        wrong = {**row, "raw": {"before": {"index_hat": 16}, "index_hat": 9}}
        with self.assertRaises(ValueError):
            archive.compare_shared([row], [wrong], "pgid_gspp")


if __name__ == "__main__":
    unittest.main()
