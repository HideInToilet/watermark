import itertools
import unittest

from experiments import geometry_report as g


class BlindGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = g.archive()
        cls.data = g.validate(cls.rows)

    def test_endpoints(self):
        counts = {name: (total, x, y) for name, total, x, y, _ in g.comparisons(self.data)}
        self.assertEqual(counts, {"transfer": (160, 57, 158), "replication": (96, 4, 29),
                                  "compression": (160, 41, 62)})
        self.assertEqual(len(self.rows), 8000)

    def test_signed_cost_and_conflicts(self):
        expected = {"transfer": (1120, 522, 679, 3, 1), "replication": (384, 221, 306, 8, 3)}
        for name, totals in expected.items():
            got, _ = g.metrics(self.data, name, "phase")
            names = ("signed", "signed_reads", "retained", "new_F", "new_U")
            self.assertEqual(tuple(got[k] for k in names), totals)

    def test_control_coverage(self):
        for name, (groups, size, _, controls, methods) in g.CONDITIONS.items():
            for m in methods:
                q, _ = g.metrics(self.data, name, m)
                self.assertEqual(q["unsigned"], groups * size * len(controls))
                self.assertEqual(q["wrong"], q["unsigned"])
                self.assertLessEqual(q["signed_reads"], q["signed"])

    def test_reject_duplicate_or_missing(self):
        with self.assertRaises(ValueError):
            g.validate(self.rows[:-1])
        with self.assertRaises(ValueError):
            g.validate([self.rows[0], *self.rows])

    def test_preserve_resolved_decisions(self):
        for value in ("U1", "W1", "F1"):
            invalid = dict(self.rows[0], arm="signed", baseline=value, read_twice="1")
            with self.assertRaisesRegex(ValueError, "conditional"):
                g.validate([invalid])

    def test_exact_two_sided(self):
        for seq in [(0, 0, 0), (1, -2, 3), (1, 1, 1, 1, 1), (-2, -3, 1, 0)]:
            n = sum(abs(sum(a * b for a, b in zip(s, seq))) >= abs(sum(seq))
                    for s in itertools.product((1, -1), repeat=len(seq)))
            self.assertEqual(g.exact_p(seq), n / 2 ** len(seq))

    def test_explicit_definition(self):
        for tasks in ([], ["unknown"], [g.CROP, g.CROP]):
            with self.assertRaises(ValueError):
                g.metrics(self.data, "transfer", "phase", tasks)
        with self.assertRaises(ValueError):
            g.metrics(self.data, "replication", "fourth")
