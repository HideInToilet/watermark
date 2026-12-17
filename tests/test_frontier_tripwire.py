"""Numerical checks of the Table 7 watermark. No image model is loaded."""

import hashlib
import itertools
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import erf, logsumexp

from experiments.frontier import sembind
from experiments.frontier import tripwire as tw
from experiments.frontier import tripwire_polar as polar


class PolarTests(unittest.TestCase):
    def test_crc24c_polynomial_division(self):
        data = bytes(range(16))
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
        dividend = int.from_bytes(b"\xff\xff\xff" + data, "big") << 24
        while dividend.bit_length() > 24:
            dividend ^= 0x1B2B117 << (dividend.bit_length() - 25)
        self.assertEqual(np.packbits(polar.crc24c(bits)).tobytes(), dividend.to_bytes(3, "big"))

    def test_information_set(self):
        info = polar.information_set()
        self.assertEqual(len(info), 152)
        self.assertTrue((np.diff(info) > 0).all())
        self.assertEqual(
            hashlib.sha256(info.astype("<u2").tobytes()).hexdigest(),
            "55320a77ff2a85b310c522438e5c06b8d87352928690d82a39b5459398f187a2",
        )

    def test_list_pruning_against_exact_short_code_marginals(self):
        # Enumerate the entire N=8 channel, including undecided frozen bits.
        # This tests path ancestry and metric updates independently of the fast tree.
        rows = np.array(list(itertools.product((0, 1), repeat=8)), np.uint8)
        kernel = np.array([[1, 0], [1, 1]], dtype=np.uint8)
        codewords = (rows @ np.kron(kernel, np.kron(kernel, kernel))) % 2
        rng = np.random.default_rng(914)
        for info in (np.array([0, 2, 5, 6]), np.array([1, 3, 4, 7]), np.array([3, 6, 7])):
            for size in (1, 3, 8):
                llr = rng.normal(size=8)
                log_probability = -codewords.astype(float) @ llr
                paths = [()]
                for j in range(8):
                    options = (0, 1) if j in info else (0,)
                    scores = {}
                    for history in paths:
                        for bit in options:
                            prefix = (*history, bit)
                            take = np.all(rows[:, : j + 1] == prefix, axis=1)
                            scores[prefix] = logsumexp(log_probability[take])
                    paths = sorted(scores, key=scores.get, reverse=True)[:size]
                expected = np.array(paths)[:, info]
                np.testing.assert_array_equal(polar._list_decode(llr, info, size), expected)

    def test_crc_selects_a_lower_ranked_valid_path(self):
        h = np.random.default_rng(100).integers(0, 2, size=128, dtype=np.uint8)
        i = int(polar.information_set()[0])
        coordinates = np.arange(polar.SIZE)
        toggled = (coordinates & i) == coordinates
        llr = (1 - 2.0 * polar.encode(h)) * np.where(toggled, -0.001, 5.0)
        paths = polar._list_decode(llr, polar.information_set(), 8)
        self.assertFalse(np.array_equal(paths[0, 128:], polar.crc24c(paths[0, :128])))
        np.testing.assert_array_equal(polar.decode(llr), h)
        self.assertIsNone(polar.decode(np.zeros(polar.SIZE)))
        with self.assertRaises(ValueError):
            polar.decode(np.full(polar.SIZE, np.nan))
        with self.assertRaises(ValueError):
            polar.encode(np.full(128, 2))


class TripwireTests(unittest.TestCase):
    def test_quantile_reflection_and_key_separation(self):
        key = bytes(range(32))
        field = tw.Field.from_key(key, 3)
        original = erf(field.reference / math.sqrt(2))
        flipped = erf(field.reflected / math.sqrt(2))
        np.testing.assert_allclose(original + flipped, 1.0, atol=2e-15, rtol=0)
        self.assertGreater(float(field.reference.min()), 0.0)
        np.testing.assert_array_equal(field.pad, tw.Field.from_key(key, 3).pad)
        for other in (tw.Field.from_key(key[::-1], 3), tw.Field.from_key(key, 4)):
            self.assertFalse(np.array_equal(field.pad, other.pad))
            self.assertFalse(np.array_equal(field.reference, other.reference))

    def test_soft_demapper(self):
        rng = np.random.default_rng(42)
        unit = tw.Field.from_key(bytes(range(32)), 234)
        bits = rng.integers(2, size=128, dtype=np.uint8)
        signed = unit.embed(bits) * 0.6 + 0.8 * rng.normal(size=polar.SIZE)
        got, fields = unit.read(signed)
        np.testing.assert_array_equal(got, bits)
        mean = (unit.reference + unit.reflected) / 2
        t = 128 * np.corrcoef(signed, mean)[0, 1]
        self.assertAlmostEqual(fields["reference_z"], t)
        with patch.object(polar, "decode", return_value=None) as decode:
            unit.read(signed)
        a = fields["gain"]
        expected = ((signed - a * unit.reflected) ** 2 - (signed - a * unit.reference) ** 2) / (
            2 * fields["variance"]
        )
        np.testing.assert_allclose(
            decode.call_args.args[0], np.where(unit.pad, -expected, expected), atol=1e-13
        )

    @staticmethod
    def record(count):
        diff = np.arange(128) < count
        return {
            "index_hat": 0,
            "reference_z": -1,
            "mismatch": np.packbits(diff).tobytes().hex(),
            "score": tw.semantic_score(diff),
        }

    def test_four_way_verdict_and_score_replay(self):
        self.assertEqual(
            hashlib.sha256(tw.PROBS.astype("<f8").tobytes()).hexdigest(),
            "b4a6b02d5074119b9a7a0ed6c905897f9696c8b206db6a75cf8e246123f55c93",
        )
        for method in tw.METHODS:
            self.assertEqual(tw.classify(method, {"index_hat": None}), "N")
            crc_fail = {"index_hat": 0, "mismatch": None, "reference_z": 2.0}
            self.assertEqual(tw.classify(method, crc_fail), "U")
            self.assertEqual(tw.classify(method, {**crc_fail, "reference_z": 1.99}), "F")
            self.assertEqual(tw.classify(method, self.record(0)), "W")
            self.assertEqual(tw.classify(method, self.record(128)), "F")
            with self.assertRaises(ValueError):
                tw.classify(method, {**self.record(0), "score": 0.0})

    def test_calibration_cap(self):
        method = tw.METHODS[0]
        nulls = [{"index_hat": None}] * 1000
        with self.assertRaises(ValueError):
            tw.calibrate(method, nulls[:-1])
        nulls[:5] = [self.record(0)] * 5
        self.assertEqual(tw.calibrate(method, nulls)["minimum_score"], tw.NATIVE)
        nulls[5] = self.record(40)
        self.assertEqual(tw.calibrate(method, nulls)["minimum_score"], tw.STRICT)
        nulls[5] = self.record(0)
        with self.assertRaises(ValueError):
            tw.calibrate(method, nulls)

    def test_two_pass_issuance_and_blind_query(self):
        # The backend is a numeric fixture. It records the two latent batches
        # and supplies deterministic 1024-bit values for the masker interface.
        class Capture:
            def __init__(self):
                self.calls = []

            def generate(self, prompts, latents):
                self.calls.append(latents.astype(np.float32))
                return [
                    np.random.default_rng(i).integers(2, size=1024, dtype=np.uint8)
                    for i in range(len(prompts))
                ]

        key = bytes(range(32))
        ids = [0, 2**32 - 1]
        for method in tw.METHODS:
            backend = Capture()
            with patch.object(tw, "_masker", return_value=np.stack):
                issuer = tw.Adapter(method, backend)
                reader = tw.Adapter(method, None)
            with self.assertRaises(ValueError):
                issuer.issue(["a", "b"], key, [3, 10], [3, 3])
            images = issuer.issue(["a", "b"], key, [3, 10], ids)
            first, last = backend.calls
            np.testing.assert_array_equal(np.sign(first), np.sign(last))
            base = method.removeprefix("tripwire_")
            for z, seed, i in zip(first, [3, 10], ids, strict=True):
                raw = sembind._latent(base, key, seed, i)
                np.testing.assert_array_equal(np.sign(z), np.sign(raw))
            self.assertFalse(np.array_equal(first, last))
            traces = [{50: z} for z in last]
            images[0][128:] ^= 1
            images[1][:128] ^= 1
            rows = reader.score(images[::-1], traces[::-1], [key] * 2)
            self.assertEqual([r["index_hat"] for r in rows], list(reversed(ids)))
            self.assertEqual([tw.classify(method, r) for r in rows], ["F", "W"])
            self.assertEqual(json.loads(json.dumps(rows, allow_nan=False)), rows)
            wrong = reader.score(images, traces, [key[::-1]] * 2)
            self.assertEqual([tw.classify(method, r) for r in wrong], ["N", "N"])
            with self.assertRaises(ValueError):
                reader.score(images, traces, [key])
            with self.assertRaises(ValueError):
                reader.score(images, [traces[0], {50: np.zeros((64, 64))}], [key] * 2)
