"""Protocol invariants for the low-compute issuer and query-only verifier."""

import unittest

import numpy as np

from experiments.budget.profile import direct_scores, inputs
from pilotbind.carrier import latent_to_dct
from pilotbind.lite.backend import step_map
from pilotbind.lite.codec import Reader, Recipe, decision, issue, scores
from pilotbind.lite.projection import OrthogonalSketch
from pilotbind.recovery.multitime import projected_scores
from pilotbind.recovery.verified import decision as v2_decision
from pilotbind.trajectory import STEPS


class ExactTransport:
    def __init__(self, features):
        self.f = features
        self.calls = []

    def preview(self, prompts, latents, *, steps, order):
        self.calls.append((steps, order))
        return list(latents)

    def generate(self, prompts, latents):
        self.calls.append((50, 1))
        return list(latents)

    def features(self, images):
        return [self.f for _ in images]

    def purify(self, images):
        return images

    def sscd(self, images):
        return [self.f["sscd"] for _ in images]


class TestCodec(unittest.TestCase):
    def test_adjoint_scores(self):
        for seed in range(9):
            key, i, rng, f = inputs(seed)
            s = OrthogonalSketch(key.k_prng, i)
            signs = key.encode_signs(i, rng)[0]
            z = latent_to_dct(s.embed(signs, f)).ravel()
            ref = projected_scores(z, s, signs, f)
            fast = scores(z, s, signs, f, 1.0)
            direct = direct_scores(z, s, signs, f)
            self.assertEqual(set(direct), set(fast))
            for k, v in fast.items():
                self.assertAlmostEqual(ref[k], v, places=11)
                self.assertAlmostEqual(direct[k], v, places=11)
            bad = z.copy()
            bad[4] = np.nan
            with self.assertRaises(ValueError):
                scores(bad, s, signs, f, 1.0)

    def test_independent_blind_verification(self):
        from pilotbind.recovery.trellis import SignTrellis

        key = SignTrellis(bytes(32))
        _, i, rng, f = inputs(8)
        b = ExactTransport(f)
        for recipe in [Recipe((24,), (1.0,), 1), Recipe((12, 16), (1.0, 0.7), 0.7, 2)]:
            b.calls.clear()
            ims = issue(b, key, ["scene"], [i], [rng], recipe)
            self.assertEqual(b.calls, [(v, recipe.order) for v in recipe.previews] + [(50, 1)])
            trace = [{t: ims[0] for t in STEPS}]
            verifier = Reader(ExactTransport(f), recipe.strength)
            raw = verifier.score(ims, trace, [bytes(32)])[0]
            self.assertEqual(raw["index_hat"], i)
            self.assertEqual(decision(raw), ("W", "verified"))
            self.assertEqual(decision(raw), v2_decision(raw))
            wrong = verifier.score(ims, trace, [bytes([1]) * 32])[0]
            self.assertEqual(decision(wrong), ("N", "no_frame"))

    def test_budget_validation(self):
        for n in (12, 16, 20, 25, 30, 32, 40, 50):
            mapping = step_map(n)
            self.assertEqual(mapping[n], 50)
            self.assertEqual(tuple(mapping.values()), STEPS)
        with self.assertRaises(ValueError):
            step_map(8)
        with self.assertRaises(ValueError):
            Recipe((12, 15), (1.0,), 0.95)
        with self.assertRaises(ValueError):
            Recipe((80,), (1.0,), 0.7)


if __name__ == "__main__":
    unittest.main()
