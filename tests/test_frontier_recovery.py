"""Synthetic checks of blind recovery, evidence separation and a bounded signing schedule."""

import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pilotbind import keys
from pilotbind.carrier import dct_to_latent
from pilotbind.channel import SIZE, Sketch
from pilotbind.recovery import api
from pilotbind.recovery.compact import CompactTrellis
from pilotbind.recovery.multitime import equalize, recover, states
from pilotbind.recovery.trellis import SignTrellis
from pilotbind.recovery.verified import Verifier, agreement, decision, issue
from pilotbind.trajectory import STEPS


def sample():
    rng = np.random.default_rng(175)
    return {
        k: rng.normal(size=d)
        for k, d in (("sscd", 16), ("dinov2", 12), ("local_grid", (16, 6)), ("phys_lf", 7))
    }


class Identity:
    """Synthetic latent channel. No image model used."""

    def __init__(self):
        self.passes = 0

    def generate(self, prompts, latents):
        self.passes += 1
        return list(latents)

    def features(self, images):
        return [sample() for _ in images]

    def invert(self, images):
        return [{s: im for s in STEPS} for im in images]

    def sscd(self, images):
        return [sample()["sscd"] for _ in images]

    def purify(self, images):
        return images


class TestRecovery(unittest.TestCase):
    def test_private_store_and_verified_index(self):
        backend = Identity()
        with tempfile.TemporaryDirectory() as d, patch.object(api, "image512", lambda z: z):
            a, b = (Path(d) / f"{i}.sqlite" for i in range(2))
            keys.create(a)
            keys.create(b)
            with self.assertRaises(ValueError):
                api.issue(backend, a, " ")
            i, signal = api.issue(backend, a, "garden")
            self.assertEqual(i, 0)
            result = api.verify(backend, a, signal)
            self.assertEqual((result["verdict"], result["authenticated_index"]), ("Watermarked", i))
            self.assertIsNone(api.verify(backend, b, signal)["authenticated_index"])
            self.assertEqual(keys.reserve(a), 1)
            self.assertEqual(keys.reserve(b), 0)

    def test_trellis_bounds_and_errors(self):
        for cls in (SignTrellis, CompactTrellis):
            key = cls(bytes(range(32)))
            other = cls(bytes(32))
            rng = np.random.default_rng(4082)
            for index in [0, 2**32 - 1]:
                signal, same, _ = key.encode_signs(index, rng)
                np.testing.assert_array_equal(signal, same)
                wrong = other.decode_blind(signal)
                self.assertFalse(wrong["detected"])
                view = signal + rng.normal(size=SIZE) * 2.5
                result = key.decode_blind(view)
                self.assertEqual(index, result["index_hat"])
                np.testing.assert_array_equal(result["sigma_hat"], signal)
            for invalid in (-1, 2**32, True):
                with self.assertRaises(ValueError):
                    key.encode_signs(invalid, rng)
            for bad in [np.zeros(SIZE), np.full(SIZE, np.nan), np.ones(SIZE + 1)]:
                self.assertFalse(key.decode_blind(bad)["detected"])
            with self.assertRaises(ValueError):
                cls(b"incomplete")

    def test_existing_issuer_keeps_original_owner_check(self):
        from pilotbind.carrier import latent_to_dct
        from pilotbind.recovery.legacy import TemporalReaderKey

        with tempfile.TemporaryDirectory() as d:
            store = Path(d) / "issuer.sqlite"
            keys.create(store)
            key, i = keys.issuance_key(store)
            signs, _, _ = key.encode_signs(i, np.random.default_rng(275))
            z = dct_to_latent(signs)
            trace = {step: z for step in STEPS}
            reader = TemporalReaderKey(keys.verifier_key(store), trace)
            clean = latent_to_dct(z)
            self.assertEqual(reader.decode_blind(clean)["index_hat"], i)
            flipped = clean.copy()
            flipped[key.HALF :] *= -1
            self.assertIsNone(reader.decode_blind(flipped)["index_hat"])
            # The header ranking is independent of the owner coordinates.
            first = reader.estimate(clean)
            second = reader.estimate(flipped)
            np.testing.assert_array_equal(first.payload, second.payload)
            self.assertEqual(first.score, second.score)

    def test_header_recovers_on_an_earlier_state(self):
        key = SignTrellis(b"1" * 32)
        rng = np.random.default_rng(42)
        sign, _, _ = key.encode_signs(385, rng)
        path = {t: np.zeros((4, 64, 64)) for t in STEPS}
        path[15] = dct_to_latent(sign)
        match = recover(key, states(path))
        self.assertEqual((match.index, match.view), (385, "early"))
        with self.assertRaises(ValueError):
            states({50: path[15]})

    def test_equalizer_does_not_fit_its_own_target(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(len(STEPS), 4, 4096))
        y = rng.normal(size=SIZE)
        a = equalize(x, y)
        y.reshape(4, -1)[:, 17] += 1000
        b = equalize(x, y)
        np.testing.assert_array_equal(a.reshape(4, -1)[:, 17], b.reshape(4, -1)[:, 17])
        self.assertGreater(np.linalg.norm(a - b), 1)
        with self.assertRaises(ValueError):
            equalize(x, y[:-1])

    def test_bounded_updates_and_one_image_only(self):
        backend = Identity()
        seed = b"o" * 32
        key = SignTrellis(seed)
        rs = [np.random.default_rng(42)]
        marked = issue(backend, key, ["garden"], [19], rs)
        self.assertEqual(backend.passes, 5)
        trace = {t: marked[0] for t in STEPS}
        reader = Verifier(backend)
        self.assertEqual(
            list(inspect.signature(reader.score).parameters), ["images", "paths", "masters"]
        )
        r = reader.score(marked, [trace], [seed])[0]
        self.assertEqual(r["index_hat"], 19)
        self.assertEqual(decision(r)[0], "W")
        self.assertEqual(decision(reader.score(marked, [trace], [b"x" * 32])[0])[0], "N")
        self.assertEqual(backend.passes, 5)
        with self.assertRaises(ValueError):
            issue(backend, key, ["a", "b"], [1, 1], rs * 2)

    def test_decision_boundaries_and_integrity(self):
        self.assertEqual(decision({"index_hat": None})[0], "N")
        row = {"index_hat": 1, "fused": {}, "pc": {"cos": 0.01, "bits": 3}}
        self.assertEqual(decision(row)[0], "U")
        for score, label in [
            (0.95, "W"),
            (0.57, "W"),
            (0.5699, "U"),
            (0.52, "U"),
            (0.5199, "F"),
            (0.15, "F"),
        ]:
            raw = dict.fromkeys(("sscd", "dinov2", "phys_lf", "local_grid"), score)
            row["fused"] = {**raw, "signed": 30, "precision": 30}
            self.assertEqual(decision(row)[0], label)
        row["fused"]["signed"] = 1.0
        self.assertEqual(decision(row)[0], "U")
        row["fused"]["sscd"] = float("nan")
        with self.assertRaises(ValueError):
            agreement(row["fused"])

    def test_content_readout_and_purification_veto(self):
        high = {
            "sscd": 1.4,
            "dinov2": 0.8,
            "phys_lf": 0.4,
            "local_grid": -0.2,
            "signed": 5,
            "precision": 3,
        }
        self.assertAlmostEqual(agreement(high), 0.35 + 0.32 + 0.04 - 0.03)
        row = {"index_hat": 0, "fused": high}
        for cos, bits, label in [(0.2, 34, "W"), (0.201, 34, "U"), (0.2, 35, "U")]:
            row["pc"] = {"cos": cos, "bits": bits}
            self.assertEqual(decision(row)[0], label)

    def test_no_candidate_output_for_unrelated_channel(self):
        key = SignTrellis(b"2" * 32)
        ref = Sketch(key.k_prng, 103).pilot
        noise = np.tile(ref.reshape(1, 4, -1), (len(STEPS), 1, 1))
        self.assertIsNone(recover(key, noise))


if __name__ == "__main__":
    unittest.main()
