"""Independent finite enumeration of the joint verification sensitivity curve."""
import itertools
import math
import random
import unittest

from experiments.score_completion import audit


def reference(rows, cutoff, k, favorable):
    candidates = [math.inf, *(x for row in rows for group in row for x in group if x is not None)]
    def costs(t):
        out = []
        for good, changed in rows:
            a = sum(not favorable if x is None else x < t for x in good)
            b = sum(x is not None and x >= t for x in changed)
            out.append(a + b)
        return out
    vectors = [costs(v) for v in candidates]
    def corrections(m):
        # Exhaustively choose the m releases and the common threshold.
        return min(sum(t) for vec in vectors for t in itertools.combinations(vec, m))
    return (
        costs(cutoff).count(0), max(v.count(0) for v in vectors),
        corrections(k), corrections(k + 1) if k < len(rows) else None,
        corrections(len(rows)),
    )


class TestCompletion(unittest.TestCase):
    def compare(self, rows, cutoff, k, favorable):
        result = audit(iter(rows), cutoff, k, favorable=favorable)
        self.assertEqual(
            (result.fixed_success, result.best_success, result.changes_to_target,
             result.changes_to_exceed, result.changes_to_all),
            reference(rows, cutoff, k, favorable),
        )
        self.assertLessEqual(result.fixed_success, result.best_success)

    def test_missing_and_repeated_scores(self):
        rows = [([None], [None]), ([0, None], [0, 0]), ([1, 1], [-1])]
        r = audit(rows, 0, 3)
        self.assertEqual((r.fixed_success, r.best_success), (2, 2))
        self.assertEqual((r.observed, r.missing_ordinary, r.missing_replacements), (6, 2, 1))
        self.assertEqual(r.changes_to_all, 1)
        self.assertIsNone(r.changes_to_exceed)
        self.assertEqual((r.cut_patterns, r.sources), (4, 3))
        self.assertEqual(audit(rows, 0, 3, favorable=False).changes_to_all, 3)
        self.compare([([None], [None])], 0, 1, True)
        self.compare([([None], [None])], 0, 1, False)

    def test_every_small_tie(self):
        for a, b, c, d in itertools.product((None, 0, 1), repeat=4):
            for flag in (True, False):
                for k in (0, 1, 2):
                    self.compare([([a], [b]), ([c], [d])], 1, k, flag)

    def test_unequal_width_and_missing(self):
        rng = random.Random(1024)
        def sample():
            return [rng.choice([None, -2, -1, 0, 0, 3]) for _ in range(rng.randrange(1, 5))]
        for _ in range(175):
            rows = [(sample(), sample()) for _ in range(rng.randrange(1, 8))]
            for flag in (True, False):
                self.compare(rows, -1, rng.randrange(len(rows) + 1), flag)

    def test_recount_archive(self):
        from experiments.score_completion import benchmark
        lite, raw, optimistic = benchmark()
        self.assertEqual((lite.fixed_success, raw.fixed_success, raw.best_success), (490, 437, 438))
        self.assertEqual((optimistic.observed, optimistic.missing_ordinary,
                          optimistic.missing_replacements), (3790, 75, 135))
        self.assertEqual((optimistic.fixed_success, optimistic.best_success,
                          optimistic.changes_to_target, optimistic.changes_to_exceed), (471, 472, 27, 29))

    def test_invalid(self):
        row = [([1], [0])]
        for v in [[], [([], [0])], [([0], [])], [([math.nan], [1])],
                  [([1], [-math.inf])], [([True], [1])], [([1], ['1'])]]:
            with self.assertRaises(ValueError):
                audit(v, 0, 1)
        for bad in [-1, 2, 1.2, True]:
            with self.assertRaises(ValueError):
                audit(row, 0, bad)
        with self.assertRaises(ValueError):
            audit(row, math.inf, 1)
        with self.assertRaises(ValueError):
            audit(row, 0, 1, favorable=1)


if __name__ == '__main__':
    unittest.main()
