"""CSGuard equations on small synthetic arrays. No image model is loaded."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.special import betainc
from scipy.stats import binom

from experiments.frontier import csguard as cs
from experiments.frontier import sembind

KEY = bytes(range(32))


class ProjectionTests(unittest.TestCase):
    def test_disjoint_keys_and_pseudoinverse(self):
        rng = np.random.default_rng(314)
        n, m = 23, 17
        draw = cs._draw(KEY, n, m)
        self.assertEqual(draw.shape, (n, n - m))
        self.assertEqual(draw.dtype, np.float32)
        np.testing.assert_array_equal(draw, cs._draw(KEY, n, m))
        self.assertFalse(np.array_equal(draw, cs._draw(KEY[::-1], n, m)))
        with self.assertRaises(ValueError):
            cs._draw(KEY, m, m)
        with self.assertRaises(ValueError):
            cs._draw(KEY[:16], n, m)

        q, _ = np.linalg.qr(draw.astype(float), mode="complete")
        basis, complement = np.split(q, [n - m], axis=1)
        # A non-orthogonal full row rank matrix with the prescribed nullspace.
        a = (np.eye(m) * 5 + rng.normal(size=(m, m))) @ complement.T
        clean, anchor = rng.normal(size=(2, n))
        expected = clean - np.linalg.pinv(a) @ (a @ clean - a @ anchor)
        got = cs._project(clean, anchor, basis)
        np.testing.assert_allclose(got, expected, atol=1e-12)
        np.testing.assert_allclose(a @ got, a @ anchor, atol=1e-12)
        np.testing.assert_allclose(cs._project(got, anchor, basis), got, atol=1e-12)

    def test_grid_and_prediction_types(self):
        class Grid:
            initial_alpha_cumprod = 1.0
            alphas_cumprod = np.linspace(1, 0.01, 1000)
            config = SimpleNamespace(prediction_type="epsilon")

            def set_timesteps(self, n):
                self.timesteps = np.arange(n) * 20 + 1

        scheduler = Grid()
        levels = cs._levels(scheduler)
        self.assertEqual(len(levels), 51)
        self.assertEqual(levels[0], (1.0, 0.0))
        self.assertAlmostEqual(levels[50][0] ** 2, scheduler.alphas_cumprod[981])
        self.assertAlmostEqual(levels[1][1] ** 2, 1 - scheduler.alphas_cumprod[1])
        scheduler.config.prediction_type = "v_prediction"
        self.assertEqual(cs._levels(scheduler), levels)
        scheduler.config.prediction_type = "sample"
        with self.assertRaises(ValueError):
            cs._levels(scheduler)
        scheduler.config.prediction_type = "epsilon"
        scheduler.alphas_cumprod[121] = np.nan
        with self.assertRaises(ValueError):
            cs._levels(scheduler)

    def test_native_ddim_against_literal_algorithms(self):
        rng = np.random.default_rng(194)
        n, m = 15, 12
        a = rng.standard_normal((m, n))
        pinv = np.linalg.pinv(a)
        basis = np.linalg.qr(a.T, mode="complete")[0][:, m:]
        alpha = np.exp(-(np.arange(51) ** 2) / 900)
        levels = list(zip(np.sqrt(alpha), np.sqrt(1 - alpha), strict=True))
        noise = rng.standard_normal((50, n))
        initial = rng.standard_normal(n)

        def reference(inverse):
            x = initial.copy()
            y = a @ x if inverse else None
            for t in range(50) if inverse else range(50, 0, -1):
                eps = noise[t if inverse else t - 1]
                clean = (x - np.sqrt(1 - alpha[t]) * eps) / np.sqrt(alpha[t])
                if t == 20 and not inverse:
                    y = a @ clean
                if t < 20:
                    clean -= pinv @ (a @ clean - y)
                target = alpha[t + 1 if inverse else t - 1]
                x = np.sqrt(target) * clean + np.sqrt(1 - target) * eps
            return x, y

        def solve(inverse, velocity):
            slots, anchors = [], []

            def predict(z, slot):
                slots.append(slot)
                eps = noise[slot]
                s, r = levels[slot if inverse else slot + 1]
                return (eps - r * z) / s if velocity else eps

            def project(clean, anchor):
                anchors.append(a @ anchor)
                return cs._project(clean, anchor, basis)

            z = cs._solve(initial, levels, predict, project, inverse=inverse, velocity=velocity)
            return z, slots, anchors

        for inverse in (True, False):
            expected, measurement = reference(inverse)
            for velocity in (True, False):
                z, slots, anchors = solve(inverse, velocity)
                np.testing.assert_allclose(z, expected, atol=1e-12)
                self.assertEqual(slots, list(range(50) if inverse else range(49, -1, -1)))
                self.assertEqual(len(anchors), 20 if inverse else 19)
                for anchor in anchors:
                    np.testing.assert_allclose(anchor, measurement, atol=1e-12)


class DecisionTests(unittest.TestCase):
    def test_nominal_and_ideal_binomial_cutoffs(self):
        name = "csguard"
        # The public GS code tests the upper tail above i and accepts at i itself.
        cutoff = next(i for i in range(256) if betainc(i + 1, 256 - i, 0.5) <= 1e-10)
        self.assertEqual(cs.native(name), {"minimum_matches": cutoff})
        self.assertEqual(cs.classify(name, {"matches": cutoff}), "W")
        self.assertEqual(cs.classify(name, {"matches": cutoff - 1}), "N")
        for p, minimum in [(1e-10, cs.EXACT_1E10), (1e-6, cs.EXACT_1E6)]:
            self.assertLessEqual(binom.sf(minimum - 1, 256, 0.5), p)
            self.assertGreater(binom.sf(minimum - 2, 256, 0.5), p)
        self.assertEqual(cutoff + 1, cs.EXACT_1E10)
        with self.assertRaises(ValueError):
            cs.classify("gs", {"matches": 256})

    def test_integer_threshold_and_ties(self):
        name = "csguard"
        rows = [{"matches": 140}] * 993 + [{"matches": 148}] * 3 + [{"matches": 149}] * 4
        point = cs.calibrate(name, rows)
        self.assertEqual(point, {"minimum_matches": 149})
        self.assertEqual(sum(cs.classify(name, r, point) == "W" for r in rows), 4)
        with self.assertRaises(ValueError):
            cs.calibrate(name, rows[1:])
        with self.assertRaises(ValueError):
            cs.calibrate(name, [{"matches": 256}] * 1000)

    def test_blind_verifier_uses_query_mean_and_supplied_key(self):
        # Identity here isolates GS and the adapter contract from DDIM arithmetic.
        obj = cs.Adapter("csguard", None)
        prompts = ["a", "b"]
        seeds = [0, 2**64 - 1]
        ids = [0, 2**32 - 1]
        with patch.object(obj, "_run", side_effect=lambda initial, *_: initial) as run:
            latents = obj.issue(prompts, KEY, seeds, ids)
            self.assertEqual(run.call_args.args[1:], ([KEY, KEY], prompts))
            np.testing.assert_array_equal(latents, obj.issue(prompts, KEY, seeds, ids[::-1]))
            for x, seed, i in zip(latents, seeds, ids, strict=True):
                np.testing.assert_array_equal(x, sembind._latent("gs", KEY, seed, i))
            traces = [{0: z.astype(np.float32), 50: -z} for z in latents]
            images = [object(), object()]
            raw = obj.score(images, traces, [KEY, KEY[::-1]])
            self.assertEqual(len(run.call_args.args), 2)
            self.assertEqual(run.call_args.args[1], [KEY, KEY[::-1]])
            self.assertEqual(raw[0], {"index_hat": None, "matches": 256})
            self.assertEqual([cs.classify("csguard", row) for row in raw], ["W", "N"])
            self.assertEqual(raw, json.loads(json.dumps(raw, allow_nan=False)))
            with self.assertRaises(ValueError):
                obj.score(images, traces, [KEY])
            traces[0][0].fill(np.nan)
            with self.assertRaises(ValueError):
                obj.score(images, traces, [KEY, KEY])
