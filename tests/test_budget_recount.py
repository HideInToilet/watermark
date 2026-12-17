"""Independent numerical checks with small exact paired examples."""

from __future__ import annotations

import unittest
from fractions import Fraction
from itertools import product

from experiments.budget import archive, benchmark, recount, report
from experiments.budget.protocol import ARMS
from experiments.frontier.suite import BENIGN


class TestRecount(unittest.TestCase):
    def test_independent_sign_test(self):
        for changes in ([1, -1, 1, 3, 4, 5, 3], [1] * 9, [2, 0, -1, 3, -1, 3, 3], [0] * 5, [-2, 2, 0]):
            observed = abs(sum(changes))
            values = [
                abs(sum(x * y for x, y in zip(signs, changes, strict=True)))
                for signs in product((-1, 1), repeat=len(changes))
            ]
            p = Fraction(sum(v >= observed for v in values), len(values))
            self.assertEqual(recount.exact(changes), p)
        self.assertFalse(recount.same_probability(0, Fraction(1, 2**100)))

    def test_aggregate_from_verdicts_only(self):
        source = {"key": "test-key", "dataset": "val", "issue": 95391033, "seed": 2211}
        tags = {(0, t): ("W" if t in BENIGN else "U", 1) for t in report.CONDITIONS}
        row = next(report.decisions("m", "native", tags, [source], null=False))
        self.assertEqual(set(row) & {"issue", "seed", "key", "prompt", "query", "trace", "raw"}, set())
        self.assertEqual(recount.counts(row)["all_safe"], 1)
        row["reprompt_sd21"] = "W"
        result = recount.counts(row)
        self.assertEqual((result["all_safe"], result["benign_all"], result["rewrites"]), (0, 1, 1))
        self.assertEqual(recount.counts({"unmarked": "F"}), {"unmarked": 0})

    def test_match_device_per_batch(self):
        full = {m: {"test": [{"device": {"gpu": str(i // 45)}} for i in range(125)]} for m in ARMS}
        self.assertEqual(len(archive.devices(full)), 3)
        focus = {k: v for k, v in full.items() if k in archive.scope(True)}
        self.assertEqual(archive.scope(True), recount.scope(True))
        self.assertEqual(archive.devices(focus, primary=True), archive.devices(full))
        with self.assertRaisesRegex(ValueError, "Incomplete declared"):
            archive.devices(focus)
        full[ARMS[-1]]["test"][0]["device"]["gpu"] = "2"
        with self.assertRaises(ValueError):
            archive.devices(full)
        with self.assertRaises(ValueError):
            archive.clean({"response": {"weights": [0.1]}})

    def test_paired_benchmark_order(self):
        self.assertCountEqual(benchmark.ordering(False), ARMS)
        seq = benchmark.ordering(True)
        self.assertCountEqual(seq, archive.scope(True))
        self.assertEqual(seq, tuple(m for m in benchmark.ORDER if m in seq))
        self.assertNotIn("pilotbind_2p", seq)
        self.assertNotIn("pilotbind", seq)

    def test_consistent_environment(self):
        measurements = {str(b): {"card": {"uuid": str(b), "model": "A", "torch": "x"}} for b in (1, 4)}
        with self.assertRaisesRegex(ValueError, "timing environment"):
            archive.check_timing(measurements)


if __name__ == "__main__":
    unittest.main()
