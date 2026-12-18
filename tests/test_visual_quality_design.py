import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.visual_quality import cohort, draw


class StudyPlanTest(unittest.TestCase):
    def test_allocation(self):
        self.assertEqual(
            [x for first, end in cohort.UNITS for x in range(first, end)], list(range(cohort.N))
        )
        self.assertTrue(all(a % 20 == b % 20 == 0 for a, b in cohort.UNITS))
        self.assertEqual(cohort.N, 5900)
        self.assertEqual(cohort.COCO, 4900)
        self.assertEqual(
            len({cohort.case(i, t)["seed"] for i in range(cohort.N) for t in cohort.REPLICATES}),
            cohort.N * len(cohort.REPLICATES),
        )
        for t in cohort.REPLICATES:
            for u in range(len(cohort.UNITS)):
                self.assertCountEqual(draw.order(u, t), cohort.ISSUERS)
        self.assertEqual(cohort.groupkey("tripwire_gspp", 1, 6), cohort.groupkey("gspp_s", 1, 6))
        self.assertNotEqual(cohort.groupkey("gspp_s", 1, 6), cohort.groupkey("gspp_s", 0, 6))
        self.assertNotEqual(cohort.groupkey("gspp_s", 1, 6), cohort.groupkey(cohort.CANDIDATE, 1, 6))

    def test_quality_file_binding(self):
        import numpy as np
        from PIL import Image

        from experiments.frontier.controls import pixel_digest
        from experiments.frontier.recover import save

        x = np.stack([np.full((512, 512, 3), i, dtype=np.uint8) for i in range(4)])
        labels = pixel_digest([Image.fromarray(r) for r in x])
        with TemporaryDirectory() as d:
            f = Path(d) / "batch.npz"
            identity = draw.identity("test", 0, "seal", 12)
            save(f, identity=identity, images=x, pixels=labels)
            self.assertEqual(pixel_digest(draw.recovered(f, "test", 0, "seal", 12)), labels)
            for m, t, i in (("seal", 0, 8), ("seal", 1, 12), ("gspp_s", 0, 12)):
                with self.assertRaises(ValueError):
                    draw.recovered(f, "test", t, m, i)
            save(f, identity=identity, images=x[::-1], pixels=labels)
            with self.assertRaises(ValueError):
                draw.recovered(f, "test", 0, "seal", 12)
