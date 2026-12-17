import copy
import unittest

import numpy as np
from PIL import Image

from experiments.confirm.diagnostics import bound, randomized, rotate_ids
from experiments.confirm.quality import ALEXNET, LPIPS, PIN, validate, verify_images
from experiments.sd21.controls import loo
from experiments.sd21.protocol import ARMS, digest, hash_bytes


class TestMonotoneLimits(unittest.TestCase):
    def test_pareto_ties_union_and_joint_separation(self):
        benign = [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]
        misses = [[0.6, 0.6], [0.2, 0.0], [1.0, 0.0]]
        result = bound(benign, misses)
        self.assertEqual(result["per_miss_lower_bounds"], [0, 1, 1])
        self.assertEqual(result["min_lost_if_all_rejected"], 1)
        self.assertEqual(result["above_all_benign"], [0, 0])
        self.assertEqual(result["separable_without_loss"], 1)
        self.assertIsNone(bound(benign, np.empty((0, 2))))
        with self.assertRaises(ValueError):
            bound(benign, [[1.0, float("nan")]])

    def test_all_orthants_attain_the_bound(self):
        xs = np.random.default_rng(170).normal(size=(90, 5))
        queries = xs[:17]
        reference = xs[17:]
        got = bound(reference, queries)
        union = {j for j, x in enumerate(reference) if any(all(x >= a) for a in queries)}
        self.assertEqual(got["min_lost_if_all_rejected"], len(union))
        self.assertEqual(bound(reference, queries[::-1])["min_lost_if_all_rejected"], len(union))

    def test_shared_rotation_invariance_and_template_coherence(self):
        rng = np.random.default_rng(510)
        x = rng.normal(size=(12, 4, 4, 4, 4))
        labels = np.repeat([0, 1, 2, -1], 3)
        tokens = [str(i // 2) for i in range(len(x))]
        rot, idx = rotate_ids(tokens, 10)
        self.assertEqual(idx[0], idx[1])
        self.assertNotEqual(idx[1], idx[2])
        q = rot[0, idx]
        original = x.reshape(12, 4, 4, 16)
        varied = (x @ q[:, None, None]).reshape(original.shape)
        np.testing.assert_allclose(
            original @ original.swapaxes(-2, -1), varied @ varied.swapaxes(-2, -1), atol=1e-11
        )
        common = (x @ q[0]).reshape(1, 12, 4, -1)
        normal = original.reshape(1, 12, 4, -1)
        np.testing.assert_allclose(loo(normal, labels)[2], loo(common, labels)[2], atol=1e-12)
        result = dict(randomized(original, labels, tokens, 10))
        for arr in result.values():
            self.assertEqual(arr.shape, (10, 12))
        _, cut, d = loo(varied.reshape(1, 12, 4, -1), labels)
        np.testing.assert_array_equal(result["template_rotation"][0], d[0] > cut[0])


class TestFidelity(unittest.TestCase):
    def test_exact_pixel_digest_required(self):
        rgb = Image.new("RGB", (5, 5))
        verify_images([rgb], [hash_bytes(rgb.tobytes())])
        with self.assertRaises(ValueError):
            verify_images([rgb], ["0" * 64])

    def test_reject_inconsistent_fidelity_record(self):
        refs = {
            (0, a): {"audit": {"draft_hash": "d"}, "query_hash": "q", "uid": 100, "block": "b"}
            for a in ARMS
        }
        rows = [
            {
                "block": "b",
                "arm": a,
                "uid": 100,
                "position": 0,
                "draft": "d",
                "release": "q",
                "lpips": 0.2,
                "rgb_mse": 0.01,
                "psnr_db": 20.0,
            }
            for a in ARMS
        ]
        record = {"study": PIN, "data": digest(rows), "rows": rows, "weights": [ALEXNET, LPIPS]}
        validate(record, refs, "b", [0])
        for k, bad in (("release", "x"), ("psnr_db", 2.0), ("uid", 101), ("rgb_mse", -1.0)):
            altered = copy.deepcopy(record)
            altered["rows"][0][k] = bad
            altered["data"] = digest(altered["rows"])
            with self.assertRaises(ValueError):
                validate(altered, refs, "b", [0])
