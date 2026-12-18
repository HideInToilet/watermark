"""The private Lite command shares the allocator but never the legacy frame key."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from pilotbind import keys
from pilotbind.lite import api, cli
from pilotbind.lite.codec import Recipe
from pilotbind.recovery.trellis import SignTrellis


class TestLiteAccess(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = Path(temp.name) / "issuer.sqlite"
        keys.create(self.store)
        self.setting = api.Policy(Recipe((24,), (1.0,), 0.95), 32, True, 0.57)

    def current(self):
        with closing(sqlite3.connect(self.store)) as db:
            return keys._record(db)

    def test_policy_roundtrip_and_budgets(self):
        data = asdict(self.setting)
        self.assertEqual(api.Policy.from_dict(data), self.setting)
        self.assertEqual(self.setting.max_verify, 42)
        with self.assertRaises(ValueError):
            api.Policy.from_dict({**data, "steps": 41})
        with self.assertRaises(ValueError):
            api.Policy.from_dict({**data, "recipe": asdict(Recipe((25, 26), (1.0, 0.9), 0.95))})
        with self.assertRaises(ValueError):
            api.Policy.from_dict({**data, "accept": float("nan")})
        with self.assertRaises(ValueError):
            api.Policy.from_dict({**data, "unused": 0})

    def test_single_issuance_attempt(self):
        seed, index = self.current()
        self.assertEqual(index, 0)
        self.assertNotEqual(api._issuer(seed), seed)
        image = Image.new("RGB", (512, 512))
        service = object()
        with (
            patch.object(api, "deployed", return_value=self.setting),
            patch.object(api, "render", return_value=[image]) as mock,
        ):
            with self.assertRaises(ValueError):
                api.issue(service, self.store, " ")
            n, out = api.issue(service, self.store, "a garden")
            self.assertEqual(n, 0)
            self.assertIs(out, image)
            mock.assert_called_once()
            b, key, names, indices, random, recipe = mock.call_args.args
            self.assertIs(b, service)
            self.assertEqual(key.k_prng, SignTrellis(api._issuer(seed)).k_prng)
            self.assertEqual(
                (names, indices, random, recipe), (["a garden"], [0], [None], self.setting.recipe)
            )
            self.assertEqual(self.current(), (seed, 1))
            mock.side_effect = RuntimeError("failed draw")
            with self.assertRaises(RuntimeError):
                api.issue(service, self.store, "another garden")
            self.assertEqual(self.current(), (seed, 2))
            self.assertEqual(mock.call_count, 2)

    def test_verifying_only_reads(self):
        seed, _ = self.current()
        query = Image.new("RGB", (256, 256))
        b = Mock()
        with (
            patch.object(api, "deployed", return_value=self.setting),
            patch.object(api, "Reader") as reader,
        ):
            reader.return_value.score.return_value = [{"index_hat": None}]
            result = api.verify(b, self.store, query)
            self.assertIsNone(result["authenticated_index"])
            self.assertEqual(result["reason"], "no_frame")
            self.assertEqual(self.current(), (seed, 0))
            images, paths, keys_used = reader.return_value.score.call_args.args
            self.assertEqual(images[0].size, (512, 512))
            self.assertEqual(keys_used, [api._issuer(seed)])
            self.assertIs(paths, b.verification_path.return_value)
            b.verification_path.assert_called_once_with(images, 32)

    def test_configuration_before_gpu_load(self):
        img = self.store.with_suffix(".png")
        Image.new("RGB", (512, 512)).save(img)
        with (
            patch.object(cli, "deployed") as deployed,
            patch.object(cli, "pipeline") as pipeline,
            patch("sys.stderr"),
        ):
            deployed.return_value.response.resolve.side_effect = ValueError("Missing asset")
            with self.assertRaises(SystemExit):
                cli.main(["verify", "--key", str(self.store), "--image", str(img)])
            pipeline.assert_not_called()

    def test_no_overwrite(self):
        with patch.object(cli, "pipeline") as pipeline, patch("sys.stderr"):
            out = self.store.with_suffix(".png")
            out.write_bytes(b"existing")
            with self.assertRaises(SystemExit):
                cli.main(["issue", "--key", str(self.store), "--prompt", "a garden", "--out", str(out)])
            self.assertEqual(out.read_bytes(), b"existing")
            pipeline.assert_not_called()


if __name__ == "__main__":
    unittest.main()
