"""Offline tests for the one-step receiver and angular voting."""

import importlib.util
import unittest

import numpy as np

from experiments.frontier import fari, law
from experiments.frontier.controls import unmarked
from experiments.frontier.inputs import panel
from experiments.frontier.suite import issuer_key, origin


class TestLAW(unittest.TestCase):
    def test_rotation_norm_and_references(self):
        key = bytes(32)
        z = unmarked(2)
        x = law.embed(key, z)
        a, b = law.split(z.astype(float))
        u, v = law.split(x)
        np.testing.assert_array_equal(b, v)
        np.testing.assert_allclose(np.linalg.norm(a, axis=1), np.linalg.norm(u, axis=1))
        np.testing.assert_allclose((u * v).sum(axis=1), 0, atol=1e-12)
        score = law.read(key, x)
        self.assertEqual(score["law_circular"], 512)
        self.assertLess(score["law"], 512)
        self.assertGreater(score["law"], 400)
        np.testing.assert_array_equal(z.ravel()[law.PAIRS * 2 :], x.ravel()[law.PAIRS * 2 :])

    def test_angular_points_and_identities(self):
        raw = [{"law": i // 25 + 220, "law_circular": i // 10 + 200} for i in range(1000)]
        for method in law.METHODS:
            p = law.calibrate(method, raw)
            native = law.calibrate(method, raw, native=True)
            self.assertGreaterEqual(p["minimum_matches"], native["minimum_matches"])
            self.assertLessEqual(sum(law.classify(method, r, p) == "W" for r in raw), 5)
            with self.assertRaises(ValueError):
                law.classify(method, raw[0])
            self.assertEqual(origin(method), "law")


class TestFari(unittest.TestCase):
    def test_one_step_and_pairing(self):
        x = unmarked(41)
        y = unmarked(42)
        np.testing.assert_allclose(fari.endpoint(x, y, 0.36), 0.6 * x + 0.8 * y)
        for m, base in fari.CARRIERS.items():
            self.assertEqual(origin(m), base)
            for r in panel()["test"][:20]:
                self.assertEqual(issuer_key(m, r), issuer_key(base, r))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch not installed")
    def test_low_rank_linear(self):
        import torch

        torch.manual_seed(3412)
        net = torch.nn.Sequential(torch.nn.Linear(16, 12))
        w = torch.randn((8, 16))
        v = torch.randn((12, 8))
        t = torch.randn((3, 4, 16))
        expected = net(t) + (t @ w.T) @ v.T
        weights = {"0.lora_layer.lora_down.weight": w, "0.lora_layer.lora_up.weight": v}
        with self.assertRaises(ValueError):
            fari.attach(torch, net, weights)
        fari.attach(torch, net, weights, expected=1)
        torch.testing.assert_close(net(t), expected)


if __name__ == "__main__":
    unittest.main()
