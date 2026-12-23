"""Guarantee the public counts follow the frozen observation bank."""
import itertools
import unittest
from math import inf

from experiments import assessment as a


class AssessmentTests(unittest.TestCase):
    def test_imprint_transfer(self):
        rows, limits = a.records()
        base = a.old_originals()
        counted = a.imprint_points(rows, limits, base)
        text = (a.ROOT / "docs" / "assessment.md").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(counted), 4)
        for line in counted:
            self.assertEqual(text.count(line), 1)
        self.assertEqual(len(set(i//20+25*(i%20) for i in a.PAIRS)), 100)
        for m, total in [(a.LITE, 100), (a.TW, 98)]:
            self.assertEqual(sum(rows[m, i, "imprint"].score50 > -inf for i in a.PAIRS), total)

    def test_imprint_tie_and_missing(self):
        rows, limits = a.records()
        base = a.old_originals()
        m = a.LITE
        def accepted():
            return int(a.imprint_points(rows, limits, base)[0].split("|")[-3])
        rows[m, 0, "imprint"] = a.Score("N", limits[m])
        self.assertEqual(accepted(), 1)
        rows[m, 0, "imprint"] = a.Score("W", -inf)
        self.assertEqual(accepted(), 0)
        rows[m, 0, "imprint"] = a.Score("N", float("nan"))
        with self.assertRaisesRegex(ValueError, "score"):
            accepted()
        rows[m, 0, "imprint"] = a.Score("N", -inf)
        base[m, "control", 0] = limits[m]
        with self.assertRaisesRegex(ValueError, "control"):
            accepted()

    def test_table(self):
        records, limits = a.records()
        lines = (a.ROOT / "docs" / "assessment.md").read_text(encoding="utf-8").splitlines()
        for row in a.report(records, limits) + a.attribution(records, limits):
            self.assertEqual(lines.count(row), 1)
        self.assertEqual(len(records), 22600)

    def test_clean_only_recount(self):
        records, _ = a.records()
        calibration = a.old_originals()
        self.assertEqual(len(calibration), 6000)
        lines = (a.ROOT / "docs" / "assessment.md").read_text(encoding="utf-8").splitlines()
        rows = a.clean_policy(records, calibration)
        for row in rows:
            self.assertEqual(lines.count(row), 1)
        self.assertEqual(len(rows), 4)
        self.assertTrue(rows[-1].endswith("498 | 14 | — | — | — |"))
        records[a.LITE, 32, "wrong_key"] = a.Score("F", 1.)
        with self.assertRaisesRegex(ValueError, "control"):
            a.clean_policy(records, calibration)

    def test_original_cutoff_is_maximal_with_ties(self):
        for n in (1, 199, 200, 201, 400, 480, 499, 500):
            for failures in range(min(n, 4) + 1):
                original = [-inf] * failures + [j // 2 for j in range(n - failures)]
                for control in (-inf, -1., 0., 1., 2.):
                    t, _, _ = a.clean_cutoff(original, [control])
                    candidates = [v for v in set(original) if v > control
                                  and 200 * sum(x >= v for x in original) >= 199 * n]
                    self.assertEqual(t, max(candidates, default=None))
        for invalid in ([], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                a.clean_cutoff(invalid, [0.])
            with self.assertRaises(ValueError):
                a.clean_cutoff([0.], invalid)

    def test_identifiers_and_available_scores_are_independent_checks(self):
        bank, limits = a.records()
        def counts():
            return list(map(int, a.attribution(bank, limits)[0].strip("|").split("|")[1:]))

        self.assertEqual(counts(), [483, 489, 479, 480, 488])
        for i in range(500):
            for task in a.NORMAL:
                bank[a.LITE, i, task] = a.Score("W", 1, True, True)
            for task in a.EDITED:
                bank[a.LITE, i, task] = a.Score("F", -1, True, True)
        self.assertEqual(counts(), [500] * 5)
        bank[a.LITE, 0, a.EDITED[0]] = a.Score("U", -1, True, True)
        self.assertEqual(counts(), [499, 500, 500, 500, 500])
        bank[a.LITE, 1, a.EDITED[1]] = a.Score("F", -inf, True, True)
        self.assertEqual(counts(), [499, 499, 499, 499, 499])
        bank[a.LITE, 2, a.NORMAL[1]] = a.Score("W", 1, False, False)
        self.assertEqual(counts(), [498, 498, 498, 498, 498])

    def test_endpoint_ties_and_missing_scores(self):
        samples = [(-inf, 0), (0, 1), (1, 1), (2, 1), (0, -inf)]
        self.assertEqual(a.ceiling(samples), (1, 2))
        self.assertEqual(a.ceiling([(0, 0), (-inf, -inf)]), (0, 0))

    def test_interval_sweep_matches_exhaustive_search(self):
        intervals = list(itertools.product([-inf, 0, 1, 2], repeat=2))
        for rows in itertools.combinations_with_replacement(intervals, 3):
            direct = [sum(lo < t <= hi for lo, hi in rows) for t in (-1, 0, 1, 2, 3)]
            self.assertEqual(a.ceiling(list(rows)), (max(direct), sum(x < y for x, y in rows)))

    def test_strict_budget_with_ties_and_gates(self):
        for b in itertools.product([-inf, 0., 1.], repeat=3):
            for c in (-inf, 0., 1.):
                for k in range(4):
                    lower = a.budget_limit(list(b), [c], k)
                    for t in (-1., 0., .5, 1., 2.):
                        self.assertEqual(t > lower, c < t and sum(x >= t for x in b) <= k)
        for k in (-1, 4, 1.0, True):
            with self.assertRaises(ValueError):
                a.budget_limit([1., 1., 2.], [], k)

    def test_matched_empirical_budget(self):
        bank, _ = a.records()
        expected = [(2997, 491), (2813, 430), (2365, 188), (1843, 84)]
        self.assertEqual([a.retention(bank, m, 13) for m in a.METHODS], expected)

    def test_control_failure_cannot_pass_silently(self):
        rows, limits = a.records()
        rows[a.LITE, 0, "null_natural"] = a.Score("W", limits[a.LITE])
        with self.assertRaisesRegex(ValueError, "control"):
            a.report(rows, limits)


if __name__ == "__main__":
    unittest.main()
