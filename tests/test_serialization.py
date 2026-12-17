import unittest

from experiments.serialization import comparison


class TestReplayAccuracy(unittest.TestCase):
    def test_only_computed_values_tolerate_roundoff(self):
        line = (
            b"uid,integrated,information,distance,se_pooled,score_pooled\n12,W,1024.0,0.4,0.031,0.8\n"
        )
        self.assertEqual(comparison("queries.csv", line.replace(b"\n", b"\r\n"), line), "exact")
        near = line.replace(b"1024.0", b"1024.0000000000002")
        self.assertEqual(comparison("queries.csv", near, line), "numeric")
        for bad in (
            near.replace(b",W,", b",F,"),
            near.replace(b"\n12", b"\n13"),
            near.replace(b"0.4", b"0.400001"),
            near.replace(b"0.4", b"nan"),
            near.replace(b"0.031", b""),
            near.replace(b"0.8", b"0.80000000000001"),
            near[:-8],
        ):
            with self.assertRaises(ValueError):
                comparison("queries.csv", bad, line)

    def test_exact_integer_and_hash_validation(self):
        a = b'{"key":"ab","counts":[1,3],"average":0.31}'
        b = a.replace(b"0.31", b"0.3100000000000002")
        self.assertEqual(comparison("summary.json", a, b), "numeric")
        for name, bad in (
            ("receipts.json", b),
            ("summary.json", b.replace(b"1,3", b"1.0,3")),
            ("summary.json", b.replace(b"ab", b"bc")),
            ("summary.json", b.replace(b"1,3", b"0,3")),
            ("controls.json", b.replace(b"0.31", b"0.32")),
        ):
            with self.assertRaises(ValueError):
                comparison(name, a, bad)
