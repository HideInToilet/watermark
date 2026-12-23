import unittest

from experiments.visual_quality import paired_draw as q


class PairedDrawTest(unittest.TestCase):
    def test_table(self):
        results = q.summarize(q.load())
        text = (q.ROOT / "docs" / "assessment.md").read_text(encoding="utf-8").splitlines()
        for line in q.lines(results):
            self.assertEqual(text.count(line), 1)
        self.assertEqual(len(results), 5)
        self.assertEqual(results[q.LITE]["fid_se"], 0)
        self.assertEqual(results[q.LITE]["kid_se"], 0)
        self.assertAlmostEqual(results["unsigned"]["kid_se"], 0.0001839332513, places=10)
        self.assertAlmostEqual(results["unsigned"]["fid_se"], 0.2499524741, places=9)
        self.assertAlmostEqual(results[q.LITE]["fid"], 27.40854635, places=7)
        self.assertAlmostEqual(results[q.LITE]["sdp"], 0.3565321637, places=9)

    def test_shared_reference(self):
        panel = q.load()
        panel["distribution"][q.LITE]["YY"] += 1.0
        with self.assertRaises(ValueError):
            q.summarize(panel)

    def test_bad_block(self):
        for field in ["groups", "omissions", "group_means"]:
            panel = q.load()
            target = panel[field] if field == "groups" else panel[field][q.LITE]
            target.pop()
            with self.assertRaises(ValueError):
                q.summarize(panel)

    def test_invalid_cosine(self):
        panel = q.load()
        panel["group_means"]["unsigned"][9] = float("nan")
        with self.assertRaises(ValueError):
            q.summarize(panel)

    def test_deleted_group_se(self):
        with self.assertRaises(ValueError):
            q.jackknife([1])
        self.assertAlmostEqual(q.jackknife([1, 3]), 1)
        self.assertAlmostEqual(q.jackknife([5, 5, 5]), 0)
        self.assertAlmostEqual(q.jackknife([8, 0, 4]), 8 / 3 ** 0.5)
