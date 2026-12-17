"""Unit-level image API contract using an in-memory identity channel and no models."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from pilotbind.api import deployed_policy, issue, verify
from pilotbind.blind import Reader
from pilotbind.cli import main
from pilotbind.decision import N, U, W, decide
from pilotbind.images import Assets
from pilotbind.keys import create, reserve, verifier_key
from tests.test_blind import synthetic_trace
from tests.test_channel import features


class IdentityChannel:
    def __init__(self):
        self.transmitted = []
        self.described = []

    def generate(self, prompts, latents):
        self.transmitted.append(latents[0].copy())
        return [Image.new("RGB", (512, 512))]

    def features(self, views, *, instance_only):
        self.described.append(instance_only)
        return [{"sscd": features()["sscd"]} if instance_only else features()]

    def invert(self, images):
        return [synthetic_trace(self.transmitted[-1])]

    def purify(self, images):
        return images

    def sscd(self, images):
        return [features()["sscd"]]


class TestAPI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.db = self.folder / "private key.sqlite"
        create(self.db)
        self.channel = IdentityChannel()

    def test_roundtrip_and_no_wrong_key_feature_work(self):
        i, picture = issue(self.channel, self.db, "numbers only")
        self.assertEqual(i, 0)
        self.assertEqual(len(self.channel.transmitted), 2)
        key = verifier_key(self.db)
        policy = deployed_policy()
        obs = verify(self.channel, key, policy, picture).observation
        self.assertEqual(obs.status, "decoded")
        self.assertEqual(obs.index, i)
        self.assertEqual(obs.reading.instance_only, policy.instance_only)
        self.assertEqual(self.channel.described, [policy.instance_only] * 2)
        other = self.folder / "different.sqlite"
        create(other)
        result = verify(self.channel, verifier_key(other), policy, picture)
        self.assertEqual(result.decision.verdict, N)
        self.assertEqual(len(self.channel.described), 2)
        self.assertIsNone(result.summary()["index"])
        self.assertEqual(reserve(self.db), 1)

    def test_both_allocations_and_defective_measurements(self):
        for instance in (True, False):
            policy = replace(
                deployed_policy(),
                instance_only=instance,
                sscd_min=0.2,
                phys_min=0.15,
                pooled_min=0.5,
                distance_max=4.0,
                bit_max=128,
                cosine_max=2.0,
            )
            with patch("pilotbind.api.deployed_policy", return_value=policy):
                i, image = issue(self.channel, self.db, "numerical fixture")
                key = verifier_key(self.db)
                result = verify(self.channel, key, policy, image)
                self.assertEqual(result.decision.verdict, W)
                self.assertEqual(result.observation.index, i)
                self.assertEqual(len(result.summary()["local_similarity"]), 0 if instance else 16)
                with self.assertRaises(ValueError):
                    verify(self.channel, key, replace(policy, instance_only=not instance), image)
                for bad in (
                    replace(result.observation, index=None),
                    replace(result.observation, pc={}),
                    replace(result.observation, reading=replace(result.observation.reading, bands={})),
                ):
                    self.assertEqual(decide(bad, policy).verdict, U)
                with self.assertRaises(ValueError):
                    replace(policy, calibration_digest="x" * 64)
                broken = Mock(side_effect=ValueError("degenerate descriptor"))
                obs = Reader(key, instance_only=instance).read_lazy(
                    self.channel.invert([image])[0], broken
                )
                self.assertEqual(decide(obs, policy).verdict, U)

    def test_failed_issue_consumes_index_but_empty_input_does_not(self):
        with self.assertRaises(ValueError):
            issue(self.channel, self.db, "   ")
        self.channel.generate = Mock(side_effect=RuntimeError("unavailable"))
        with self.assertRaises(RuntimeError):
            issue(self.channel, self.db, "valid prompt")
        self.assertEqual(reserve(self.db), 1)
        db = sqlite3.connect(self.db)
        with db:
            db.execute("DELETE FROM issuer")
        db.close()
        for fn in (verifier_key, reserve):
            with self.assertRaises(ValueError):
                fn(self.db)

    def test_cli_info_and_safe_output(self):
        s = StringIO()
        with patch("pilotbind.cli.pipeline", side_effect=AssertionError("no GPU")), redirect_stdout(s):
            main(["info"])
        info = json.loads(s.getvalue())
        self.assertEqual(len(info["policy_sha256"]), 64)
        self.assertAlmostEqual(sum(info["descriptor_weights"].values()), 1.0)
        with patch("pilotbind.cli.pipeline", return_value=self.channel) as factory:
            out = self.folder / "new image.png"
            args = ["issue", "--key", str(self.db), "--prompt", "a", "--out", str(out)]
            with redirect_stdout(StringIO()):
                main(args)
                with Image.open(out) as image:
                    self.assertEqual((image.format, image.size), ("PNG", (512, 512)))
                main(["verify", "--key", str(self.db), "--image", str(out)])
            original = out.read_bytes()
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                main(args)
            self.assertEqual(out.read_bytes(), original)
            self.assertEqual(factory.call_count, 2)

    def test_instance_assets_are_minimal(self):
        env = {"PILOTBIND_SD21": str(self.folder), "PILOTBIND_SSCD": str(self.db)}
        with patch.dict(os.environ, env, clear=True):
            self.assertIsNone(Assets.from_env(instance_only=True).dinov2)
            with self.assertRaises(ValueError):
                Assets.from_env(instance_only=False)
