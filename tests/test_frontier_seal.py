"""SEAL decision logic, blind adapter boundary and synthetic patch tests."""

import hashlib
import json
import struct
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from experiments.frontier import seal
from experiments.frontier.controls import unmarked


class SealDecision(unittest.TestCase):
    def test_native_threshold_and_domain(self):
        for method in seal.METHODS:
            self.assertEqual(seal.classify(method, {"matches": 11}, None), "N")
            self.assertEqual(seal.classify(method, {"matches": 12}, None), "W")
            self.assertEqual(seal.classify(method, {"matches": 1024}, None), "W")
        for bad in (True, 0.5, -1, 1025, float("nan")):
            with self.assertRaises(ValueError):
                seal.classify("seal", {"matches": bad})
        with self.assertRaises(ValueError):
            seal.classify("seal", {"matches": 7}, {"minimum_matches": 0})
        with self.assertRaises(ValueError):
            seal.classify("unknown", {"matches": 7})

    def test_calibration_preserves_discrete_ties_and_caps_false_passes(self):
        for high in (3, 5, 6):
            counts = [18] * high + [12] * (1000 - high)
            rows = [{"matches": m} for m in counts]
            point = seal.calibrate("seal", rows)
            self.assertEqual(point["minimum_matches"], 13 if high <= 5 else 19)
            self.assertEqual(point, seal.calibrate("seal", rows[::-1]))
            self.assertEqual(point, json.loads(json.dumps(point)))
            self.assertLessEqual(sum(seal.classify("seal", r, point) == "W" for r in rows), 5)
            self.assertGreater(sum(m >= point["minimum_matches"] - 1 for m in counts), 5)
        for impossible in ([{"matches": 2}] * 999, [{"matches": 1024}] * 1000):
            with self.assertRaises(ValueError):
                seal.calibrate("seal", impossible)

    def test_public_hash_serialization(self):
        self.assertEqual(seal._public_patch(0, [0] * 7), 2082190885)
        self.assertEqual(seal._public_patch(2, [1, 0, 0, 1, 1, 0, 0]), 1531242679)
        self.assertEqual(seal._public_patch(1023, [1] * 7), 1141685415)

    def test_sentence_embedding_requires_the_published_pooling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "1_Pooling").mkdir()
            (root / "modules.json").write_text(
                json.dumps(
                    [
                        {"type": "sentence_transformers.models.Transformer", "path": ""},
                        {"type": "sentence_transformers.models.Pooling", "path": "1_Pooling"},
                    ]
                ),
                encoding="utf-8",
            )
            (root / "sentence_bert_config.json").write_text(
                json.dumps({"max_seq_length": 512, "do_lower_case": False}), encoding="utf-8"
            )
            pool = {"word_embedding_dimension": 768, "pooling_mode_mean_tokens": True}
            path = root / "1_Pooling" / "config.json"
            path.write_text(json.dumps(pool), encoding="utf-8")
            seal._pooling(root)
            path.write_text(json.dumps({**pool, "pooling_mode_cls_token": True}), encoding="utf-8")
            with self.assertRaises(ValueError):
                seal._pooling(root)

    def test_issue_uses_only_preview_semantics_and_two_generations(self):
        adapter = seal.Adapter.__new__(seal.Adapter)
        adapter.backend = Mock()
        adapter.backend.generate.side_effect = [["p0", "p1"], ["s0", "s1"]]
        refs = [np.full((4, 64, 64), i, np.float32) for i in range(2)]
        adapter._reference = Mock(
            side_effect=[
                SimpleNamespace(cpu=lambda a=r: SimpleNamespace(numpy=lambda: a)) for r in refs
            ]
        )
        prompts = ["a", "b"]
        key = bytes(range(32))
        seeds = [1234, 5678]
        out = adapter.issue(prompts, key, seeds, [1, 5])
        self.assertEqual(out, ["s0", "s1"])
        self.assertEqual(
            [c.args for c in adapter._reference.call_args_list], [("p0", key), ("p1", key)]
        )
        preview, release = adapter.backend.generate.call_args_list
        self.assertEqual(preview.args[0], prompts)
        self.assertEqual(release.args[0], prompts)
        np.testing.assert_array_equal(preview.args[1], np.stack(list(map(unmarked, seeds))))
        np.testing.assert_array_equal(release.args[1], np.stack(refs))

    def test_only_query_embedding_and_endpoint_reach_verifier(self):
        adapter = seal.Adapter.__new__(seal.Adapter)
        adapter._reference = Mock(side_effect=["r0", "r1"])
        keys = [b"a" * 32, b"b" * 32]
        traces = [{50: 22, 0: 11}, {50: 33, 0: 44}]
        with patch.object(seal, "_measure", side_effect=[{"matches": 3}, {"matches": 5}]) as measure:
            result = adapter.score(["x", "y"], traces, keys)
        self.assertEqual(result, [{"matches": 3}, {"matches": 5}])
        self.assertEqual([c.args for c in measure.call_args_list], [("r0", 22), ("r1", 33)])
        self.assertEqual(
            [c.args for c in adapter._reference.call_args_list], [("x", keys[0]), ("y", keys[1])]
        )
        with self.assertRaises(ValueError):
            adapter.score(["x"], traces, keys)
        with self.assertRaises(ValueError):
            adapter.score(["x"], traces[:1], [b"short"])


@unittest.skipUnless(find_spec("torch"), "PyTorch is optional in the CPU-only audit environment")
class SealPatchTests(unittest.TestCase):
    """No model, tokenizer, image or CUDA access. Exercise the real tensor operations on CPU."""

    def test_salted_replay_and_spatial_layout(self):
        import torch

        vector = torch.linspace(-2, 3, seal.DIM, device="cpu")
        key = bytes(range(32))
        before = torch.random.get_rng_state().clone()
        sampler = seal._Sampler("seal", torch, "cpu")
        z = sampler.sample(vector, key)
        self.assertTrue(torch.equal(z, sampler.sample(vector, key)))
        self.assertFalse(torch.equal(z, sampler.sample(vector, key[::-1])))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

        def draw(material, shape):
            seed = int(hashlib.sha256(material).hexdigest()[:16], 16)
            return torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(seed))

        for i in (1, 35, 700, 1024):
            signs = []
            for j in range(1, 8):
                prefix = b"seal/projection\0" + struct.pack(">II", i, j)
                signs.append(int(torch.dot(vector, draw(prefix + key, (768,))) > 0))
            patch_seed = b"seal/noise\0" + struct.pack(">I", i) + bytes(signs) + key
            y, x = divmod(i - 1, 32)
            expected = draw(patch_seed, (4, 2, 2))
            self.assertTrue(torch.equal(z[:, 2 * y : 2 * y + 2, 2 * x : 2 * x + 2], expected))
        for bad in (torch.zeros(768), torch.ones(100), torch.full((768,), float("nan"))):
            with self.assertRaises(ValueError):
                sampler.sample(bad, key)

    def test_release_has_no_issuer_specific_salt(self):
        import torch

        sampler = seal._Sampler("seal42", torch, "cpu")
        vector = torch.linspace(-2, 3, 768, device="cpu")
        state = torch.random.get_rng_state().clone()
        first = sampler.sample(vector, bytes(32))
        self.assertTrue(torch.equal(first, sampler.sample(vector, bytes(range(32)))))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        rng = torch.Generator(device="cpu").manual_seed(42)
        code = tuple(
            float(i + int(torch.dot(torch.randn(768, generator=rng), vector) > 0)) for i in range(7)
        )
        seed = int(hashlib.sha256(str(code).encode()).hexdigest(), 16) % (1 << 32)
        self.assertTrue(
            torch.equal(first[:, :2, :2], torch.randn((4, 2, 2), generator=rng.manual_seed(seed)))
        )

    def test_patch_norm_uses_all_channels_and_strict_distance(self):
        import torch

        ref = torch.zeros((4, 64, 64), device="cpu")
        endpoint = np.zeros((4, 64, 64), dtype=np.float32)
        endpoint[0, 0, 0] = 2.299
        endpoint[0, 0, 2] = 2.301
        endpoint[:, 4:6, 4:6] = 0.6
        endpoint[3, 63, 63] = 7.0
        self.assertEqual(seal._measure(ref, endpoint), {"matches": 1021})
        with self.assertRaises(ValueError):
            seal._measure(ref, endpoint[0])
        endpoint[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            seal._measure(ref, endpoint)
