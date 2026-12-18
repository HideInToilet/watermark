"""Accounting invariants for public-cover verification, independent of GPU assets."""

import unittest

from experiments.budget import imprint, imprint_eval, primary_checks


class PairedImprintAccounting(unittest.TestCase):
    @staticmethod
    def samples():
        return [
            {
                "position": i,
                "cover_position": j,
                "source": str(i),
                "cover": str(j),
                "query": f"q{i}",
                "decoded": i % 4 != 3,
                "same_id": i % 4 != 3,
                "label": "WFUN"[i % 4],
                "clean_label": "U" if i == 0 else "W",
                "cover_label": "N",
                "psnr": 26.5,
                "ssim": 0.75,
                "attack_seconds_per_image": 1.2,
            }
            for first in imprint.STARTS
            for i, j in imprint.indices(first)
        ]

    def test_all_pairs_retained_when_decoding_fails(self):
        s = imprint_eval.totals(self.samples())
        self.assertEqual(s["n"], 16)
        self.assertEqual(s["clean_pass"], 15)
        self.assertEqual(s["clean_and_forgery_pass"], 3)
        self.assertEqual(s["accepted_same_id"], 4)
        self.assertEqual(s["decoded"], 12)
        self.assertEqual([s[k] for k in "WFUN"], [4, 4, 4, 4])
        self.assertEqual(s["mean_psnr"], 26.5)
        self.assertAlmostEqual(s["attack_seconds"], 19.2)

    def test_no_filtering_reuse_or_reordering(self):
        r = self.samples()
        for x in (r[1:], r[::-1], [*r[:-1], r[0]]):
            with self.assertRaises(ValueError):
                imprint_eval.totals(x)
        for key, value in (
            ("ssim", float("nan")),
            ("psnr", float("inf")),
            ("cover", r[1]["cover"]),
            ("decoded", False),
            ("label", "X"),
        ):
            with self.assertRaises(ValueError):
                imprint_eval.totals([{**r[0], key: value}, *r[1:]])

    def test_control_lists(self):
        for methods in ([], ["pilotbind"], ["gspp_s", "gspp_s"]):
            with self.assertRaises(ValueError):
                primary_checks.run(None, methods, 0)


if __name__ == "__main__":
    unittest.main()
