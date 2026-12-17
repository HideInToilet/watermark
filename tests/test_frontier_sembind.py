"""Audit the SemBind adapters using synthetic endpoints, with no model loading."""

import json
import math
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.special import betainc, erf
from scipy.stats import binom, ncx2

from experiments.frontier import sembind as sb
from experiments.frontier import sembind_signs as signs
from experiments.frontier.controls import unmarked
from experiments.frontier.tripwire import Field

KEY = bytes(range(32))
OTHER = KEY[::-1]


class Binding(unittest.TestCase):
    def test_tiling_ratio_and_permutation(self):
        bits = np.arange(1024, dtype=np.uint16) % 3 == 0
        inverse = np.argsort(sb._permutation(KEY))
        self.assertEqual(len(set(inverse)), 16384)
        for method in ("gs_s", "tr_s", "gspp_s", "prc_s", "prc512_s"):
            m = sb.mask_signs(method, KEY, bits)
            self.assertEqual(m.shape, sb.SHAPE)
            self.assertFalse(np.array_equal(m, sb.mask_signs(method, OTHER, bits)))
            tiled = np.tile(1 - 2 * bits.astype(int), 16)
            if method not in ("gs_s", "tr_s"):
                tiled[8192:] = 1
            np.testing.assert_array_equal(m.ravel()[inverse], tiled)
            np.testing.assert_array_equal(m * m, np.ones(sb.SHAPE))
        for bad in (np.zeros(1023), np.zeros((1, 1024)), np.full(1024, 2)):
            with self.assertRaises(ValueError):
                sb.mask_signs("gs_s", KEY, bad)
        with self.assertRaises(ValueError):
            sb.mask_signs("gs", KEY, bits)

    def test_issuer_and_verifier_are_separate(self):
        backend = Mock()
        backend.generate.side_effect = [["draft"], ["release"]]
        with patch.object(sb, "Masker") as model:
            model.return_value.side_effect = [np.zeros((1, 1024)), np.ones((1, 1024))]
            issuer = sb.Adapter("gs_s", backend)
            verifier = sb.Adapter("gs_s", backend)
            issuer.issue(["p"], KEY, [486], [11])
            draft, marked = backend.generate.call_args_list
            np.testing.assert_array_equal(draft.args[1][0], unmarked(486))
            expected = sb._latent("gs", KEY, 486, 11)
            np.testing.assert_array_equal(marked.args[1][0], expected)
            # A query with the complemented semantic code inverts all GS signs.
            result = verifier.score(["query"], [{50: expected}], [KEY])
            self.assertEqual(result[0]["matches"], 0)
            self.assertEqual(model.return_value.call_args_list[0].args, (["draft"],))
            self.assertEqual(model.return_value.call_args_list[1].args, (["query"],))

    def test_all_public_interfaces_recover_with_matching_semantics(self):
        # The mock transports the endpoint directly. No diffusion inference.
        bits = np.random.default_rng(14).integers(0, 2, (1, 1024), dtype=np.uint8)
        backend = Mock()
        backend.generate.side_effect = lambda prompts, z: list(z)
        for method in sb.METHODS:
            with self.subTest(method=method), patch.object(sb, "Masker") as model:
                model.return_value.return_value = bits
                adapter = sb.Adapter(method, backend)
                x = adapter.issue(["p"], KEY, [2**64 - 1], [2**32 - 1])
                before = x[0].copy()
                result = adapter.score(x, [{50: x[0]}], [KEY])[0]
                wrong = adapter.score(x, [{50: x[0]}], [OTHER])[0]
                np.testing.assert_array_equal(x[0], before)
                json.dumps([result, wrong], allow_nan=False)
                self.assertEqual(sb.classify(method, result), "W")
                if method == "tr":
                    # Ring coefficients repeat within annuli. The theoretical
                    # null p-test does not ensure wrong-key rejection.
                    self.assertLess(result["p_value"], wrong["p_value"])
                    self.assertAlmostEqual(math.log10(wrong["p_value"]), -7.10030447, places=5)
                    self.assertEqual(sb.classify(method, wrong), "W")
                else:
                    self.assertEqual(sb.classify(method, wrong), "N")
                if method.removesuffix("_s") in ("prc", "gspp"):
                    self.assertEqual(result["index_hat"], 2**32 - 1)
                else:
                    self.assertIsNone(result["index_hat"])

    def test_fails_on_bad_batches_and_shapes(self):
        with self.assertRaises(ValueError):
            sb.Adapter("unknown", None)
        for method in ("gs", "gspp", "prc", "tr", "prc512"):
            adapter = sb.Adapter(method, None)
            with self.assertRaises(ValueError):
                adapter.issue(["a"], KEY, [], [0])
            with self.assertRaises(ValueError):
                adapter.score(["a"], [], [KEY])
            for item in (np.zeros(16384), np.full(sb.SHAPE, np.nan)):
                with self.assertRaises(ValueError):
                    adapter.score(["a"], [{50: item}], [KEY])
        with self.assertRaises(ValueError):
            sb.Adapter("gspp", None).issue(["a", "b"], KEY, [0, 1], [2, 2])
        with self.assertRaises(ValueError):
            sb._latent("gs", b"short", 0, 0)


class Carrier(unittest.TestCase):
    def test_gs_majority_has_the_released_spatial_layout_and_tie_rule(self):
        owner, pad = sb._gs(KEY)
        self.assertEqual(owner.shape, (4, 8, 8))
        votes = np.zeros(sb.SHAPE, dtype=np.uint8)
        for count in (32, 33):
            for block in range(count):
                row, col = divmod(block, 8)
                votes[:, row * 8 : row * 8 + 8, col * 8 : col * 8 + 8] = 1
            z = 2.0 * (votes ^ pad) - 1.0
            self.assertEqual(sb._gs_matches(z, KEY), int((owner == (count > 32)).sum()))

    def test_tree_ring_layout_and_noncentral_test(self):
        # Independent loop construction and real/imag stack of the released test.
        z = np.random.default_rng(7).normal(size=sb.SHAPE)
        seed = int.from_bytes(signs.derive(KEY, b"tree/rings"), "big")
        base = np.random.default_rng(seed).standard_normal(sb.SHAPE)
        fft = np.fft.fftshift(np.fft.fft2(base[3]))
        ring = fft.copy()
        y, x = np.ogrid[:64, :64]
        radius = (y[::-1] - 32) ** 2 + (x - 32) ** 2
        for i in range(10, 0, -1):
            ring[radius <= i * i] = fft[0, i]
        mask = radius <= 100
        self.assertEqual(int(mask.sum()), 317)
        np.testing.assert_array_equal(sb._target(KEY), ring[mask])
        out = sb._tree_issue(z, KEY)
        np.testing.assert_array_equal(out[:3], z[:3])
        target = np.r_[ring[mask].real, ring[mask].imag]
        observed = np.fft.fftshift(np.fft.fft2(z[3]))[mask]
        vector = np.r_[observed.real, observed.imag]
        sd = vector.std(ddof=1)
        expected = ncx2.cdf(np.sum(((vector - target) / sd) ** 2), 634, np.sum((target / sd) ** 2))
        self.assertAlmostEqual(sb._tree_score(z, KEY)["p_value"], expected, places=12)

    def test_prc_dimensions_and_parity(self):
        for method, width, n, checks in (
            ("gspp", 32, 8192, 8124),
            ("prc", 91, 16384, 16254),
            ("prc512", 571, 16384, 15774),
        ):
            layer = signs.get_sign_layer(method, KEY)
            code = layer.code
            self.assertEqual((code.n, code.width), (n, width))
            self.assertEqual(code.parity.shape, (checks, n))
            self.assertEqual(code.parity.nnz, 3 * checks)
            noisy, clean, payload = layer.encode_signs(608, np.random.default_rng(1))
            self.assertTrue(np.any(noisy != clean))
            self.assertEqual(payload.size, width)
            source = (clean[:n] < 0).astype(np.uint8) ^ code.pad
            np.testing.assert_array_equal((code.parity @ source) & 1, np.zeros(checks))
            if method == "gspp":
                np.testing.assert_array_equal(noisy[n:], clean[n:])
                self.assertEqual(signs._index(payload), 608)

    def test_512_decoder_agrees_with_dense_gf2_elimination_including_ties_and_rank_loss(self):
        rng = np.random.default_rng(12)
        for width in (7, 8, 71, 571):
            # An inconsistent RHS makes the original decoder's pivot order observable.
            g = rng.integers(0, 2, (width * 2, width), dtype=np.uint8)
            g[0] = 0
            g[1] = g[2]
            g[-width:] = np.eye(width, dtype=np.uint8)
            y = rng.integers(0, 2, len(g), dtype=np.uint8)
            matrix = np.column_stack((g, y))
            for i in range(width):
                j = i + np.flatnonzero(matrix[i:, i])[0]
                matrix[[i, j]] = matrix[[j, i]]
                active = matrix[:, i].astype(bool)
                active[i] = False
                matrix[active] ^= matrix[i]
            packed = np.packbits(g, axis=1, bitorder="little")
            got = signs._wide_solve(packed, y, width)
            np.testing.assert_array_equal(got, matrix[:width, -1])
            g[:, -1] = 0
            self.assertIsNone(signs._wide_solve(np.packbits(g, axis=1, bitorder="little"), y, width))

    def test_prc_detector_matches_log_likelihood_formula(self):
        layer = signs.get_sign_layer("prc", KEY)
        rng = np.random.default_rng(279)
        code = layer.code
        signed = layer.encode_signs(123, rng)[0]
        for z in (rng.standard_normal(code.n), signed * np.abs(rng.standard_normal(code.n))):
            x = erf(z / math.sqrt(7.5)) * (1 - 2.0 * code.pad) * (1 - 2 * code.noise)
            products = np.prod(x[code.parity.indices.reshape(-1, 3)], axis=1)
            a, b = np.log((1 + products) / 2), np.log((1 - products) / 2)
            const = np.sum(a**2 + b**2 - 0.5 * (a + b) ** 2) / 2
            expected = (a.sum() - (a + b).sum() / 2) / math.sqrt(const)
            self.assertAlmostEqual(code.statistic(x), expected, places=9)
            self.assertEqual(layer.decode_blind(z)["detect"], expected >= signs.PRC_LIMIT)

    def test_gspp_seed_rebuild_soft_votes_and_native_rejection(self):
        layer = signs.get_sign_layer("gspp", KEY)
        noisy, clean, payload = layer.encode_signs(0, np.random.default_rng(4))
        recovered = layer.decode_blind(noisy)
        self.assertEqual(recovered["index_hat"], 0)
        np.testing.assert_array_equal(recovered["sigma_hat"], clean)
        # A minority of strong votes beats a majority of weak contrary votes.
        z = noisy.copy()
        votes = z[8192:].reshape(2, 4, 16, 4, 16)
        votes[0] *= -0.05
        votes[1, 0] *= -0.05
        self.assertEqual(layer.decode_blind(z)["gs_matches"], 256)
        z[8192:] = -clean[8192:]
        absent = layer.decode_blind(z)
        self.assertEqual(absent["gs_matches"], 0)
        self.assertIsNone(absent["index_hat"])
        self.assertIsNone(absent["sigma_hat"])
        self.assertEqual(absent["candidate"], 0)
        self.assertEqual(layer.stream(payload).shape, (8192,))

    def test_geometry_reference_is_recoverable_without_original_seed(self):
        for method in ("prc", "gspp"):
            z = sb._latent(method, KEY, 2**63, 171)
            decoded = signs.get_sign_layer(method, KEY).decode_blind(z.ravel())
            np.testing.assert_array_equal(
                np.abs(z.ravel()), Field.from_key(KEY, decoded["index_hat"]).reference
            )
            self.assertTrue(np.isfinite(decoded["sigma_hat"]).all())


class Decisions(unittest.TestCase):
    def test_native_conventions(self):
        # The GS source uses betainc(i+1, 256-i, .5) but compares match count >= i.
        i = next(i for i in range(256) if betainc(i + 1, 256 - i, 0.5) <= 1e-6)
        self.assertEqual(i, sb.native("gs_s")["minimum_matches"])
        self.assertGreater(binom.sf(i - 1, 256, 0.5), 1e-6)
        self.assertLessEqual(binom.sf(i, 256, 0.5), 1e-6)
        row = {"matches": i, "index_hat": 17}
        self.assertEqual(sb.classify("gs_s", row), "W")
        self.assertEqual(sb.classify("gspp_s", row), "N")
        self.assertEqual(sb.classify("gspp_s", {**row, "matches": i + 1}), "W")
        self.assertEqual(sb.classify("tr_s", {"p_value": 1e-6}), "N")
        prc = {"decoded": False, "detect_z": signs.PRC_LIMIT}
        self.assertEqual(sb.classify("prc", prc), "N")
        self.assertEqual(sb.classify("prc512", prc), "W")

    def test_thresholds_preserve_ties_and_count_irrevocable_accepts(self):
        gs = [{"matches": x, "index_hat": 0} for x in [170] * 4 + [160] * 996]
        tr = [{"p_value": x} for x in [0.02] * 4 + [0.1] * 996]
        prc = [{"detect_z": float(i), "decoded": i in (0, 1)} for i in range(1000)]
        for method, rows, expected in (
            ("gs_s", gs, 4),
            ("gspp_s", gs, 4),
            ("tr", tr, 4),
            ("prc", prc, 2),
            ("prc512", prc, 5),
        ):
            point = sb.calibrate(method, rows)
            self.assertEqual(sb.calibrate(method, rows[::-1]), point)
            self.assertEqual(json.loads(json.dumps(point, allow_nan=False)), point)
            self.assertEqual(sum(sb.classify(method, r, point) == "W" for r in rows), expected)
            with self.assertRaises(ValueError):
                sb.calibrate(method, rows[:-1])
        for method, row in (
            ("prc512", {"detect_z": 0, "decoded": True}),
            ("gs", {"matches": 256}),
            ("tr", {"p_value": 0.0}),
        ):
            with self.assertRaises(ValueError):
                sb.calibrate(method, [row] * 1000)

    def test_invalid_scores_are_not_classified(self):
        for method, row in (
            ("gs_s", {"matches": True}),
            ("gs_s", {"matches": 257}),
            ("tr", {"p_value": float("nan")}),
            ("prc", {"decoded": 1}),
            ("prc512_s", {"decoded": False, "detect_z": float("inf")}),
        ):
            with self.assertRaises(ValueError):
                sb.classify(method, row)
