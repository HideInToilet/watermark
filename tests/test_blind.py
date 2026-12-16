import hashlib
import inspect
import json
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pilotbind.blind import Observation, Reader
from pilotbind.carrier import BlindGSPP
from pilotbind.channel import Sketch
from pilotbind.decision import VERSION, F, N, Policy, U, W, decide
from pilotbind.images import offline_gpu
from pilotbind.keys import create, reserve, verifier_key
from pilotbind.trajectory import STEPS, measure
from tests.test_channel import features


def policy_for(observation):
    return Policy(
        VERSION,
        False,
        0.60,
        0.215,
        0.316,
        0.09,
        25,
        tuple(observation.path.direction().ravel().tolist()),
        0.4,
        "1" * 64,
    )


def synthetic_trace(z, seed=104):
    rng = np.random.default_rng(seed)
    return {t: z + (50 - t) * 0.02 * rng.standard_normal(z.shape) if t != 50 else z for t in STEPS}


class TestBlind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = BlindGSPP.keygen("test", hashlib.sha256(b"independent generated fixtures").digest())
        cls.other = BlindGSPP.keygen("other", hashlib.sha256(b"wrong seed").digest())
        i = 2**32 - 1
        signs = cls.key.encode_signs(i, np.random.default_rng(52))[0]
        sketch = Sketch(cls.key.k_prng, i)
        cls.trace = synthetic_trace(sketch.embed(signs, features()))
        cls.reference = sketch.reference(signs)
        cls.observation = Reader(cls.key).read(cls.trace, features(), features()["sscd"])
        cls.policy = policy_for(cls.observation)

    def test_no_oracle_contract_and_correct_index(self):
        self.assertEqual(
            list(inspect.signature(Reader.read).parameters),
            ["self", "trace", "descriptors", "purified_sscd"],
        )
        x = self.observation
        self.assertEqual(x.index, 2**32 - 1)
        self.assertEqual(x.status, "decoded")
        self.assertEqual(decide(x, self.policy).verdict, W)
        copy = Observation.parse(json.loads(json.dumps(x.record(), allow_nan=False)))
        self.assertEqual(copy, x)
        other = Reader(self.other).read(self.trace, features(), features()["sscd"])
        self.assertEqual(decide(other, self.policy).verdict, N)

    def test_content_mismatch_and_ambiguous_zone(self):
        x = Reader(self.key).read(self.trace, features(0.0), features(0.0)["sscd"])
        self.assertEqual(decide(x, self.policy).verdict, F)
        r = self.observation.reading
        borderline = replace(r, scores={**r.scores, "pooled": 0.599})
        self.assertEqual(decide(replace(self.observation, reading=borderline), self.policy).verdict, U)
        nonfinite = replace(r, scores={**r.scores, "pooled": float("nan")})
        self.assertEqual(decide(replace(self.observation, reading=nonfinite), self.policy).verdict, U)

    def test_consistency_and_path_only_withdraw_acceptance(self):
        q = replace(self.observation, pc={"cos": 0.25, "bits": 27})
        self.assertEqual(decide(q, self.policy).verdict, U)
        self.assertTrue(decide(q, self.policy, use_pc=False).accepted)
        x = replace(self.policy, center=tuple(-a for a in self.policy.center))
        self.assertEqual(decide(self.observation, x).verdict, U)
        self.assertTrue(decide(self.observation, x, use_path=False).accepted)
        no_path = replace(self.observation, path=None)
        self.assertEqual(decide(no_path, self.policy).verdict, U)
        veto = replace(q, reading=replace(q.reading, all_z=2.0))
        self.assertEqual(decide(veto, x).verdict, F)
        shell = dict(q.reading.bands)
        for k, z in [("core", 8.0), ("middle", 1.0), ("high", 2.0)]:
            shell[k] = replace(shell[k], rank_z=z)
        veto = replace(self.observation, reading=replace(q.reading, bands=shell, shell_z=2.0))
        self.assertEqual(decide(veto, self.policy).reason, "shell_pilot")
        shell["middle"] = replace(shell["middle"], rank_z=3.5)
        self.assertTrue(decide(veto, self.policy).accepted)

    def test_missing_or_invalid_states_are_never_accepted(self):
        with self.assertRaises(ValueError):
            replace(self.policy, distance_max=math_nan())
        with self.assertRaises(ValueError):
            replace(self.policy, version="another method")
        with self.assertRaises(ValueError):
            decide(self.observation, replace(self.policy, instance_only=True))
        for defect in (
            {},
            {**self.trace, 50: np.ones((3, 64, 64))},
            {**self.trace, 0: np.full((4, 64, 64), math_nan())},
        ):
            obs = Reader(self.key).read(defect, features(), features()["sscd"])
            self.assertEqual(decide(obs, self.policy).verdict, U)
        obs = Reader(self.key).read(self.trace, dict(features(), sscd=np.zeros(2)), features()["sscd"])
        self.assertEqual(decide(obs, self.policy).verdict, U)
        with self.assertRaises(ValueError):
            self.key.encode_signs(2**32, np.random.default_rng(1))

    def test_orthogonal_residual_invariance(self):
        base = measure(self.trace, self.reference)
        shifted = {
            t: x.astype(np.float64) + 0.4 * self.trace[50].astype(np.float64) if t < 50 else x
            for t, x in self.trace.items()
        }
        x = measure(shifted, self.reference)
        np.testing.assert_allclose(x.residual, base.residual, atol=2.0e-12)
        self.assertAlmostEqual(x.late, base.late)
        self.assertGreater(np.linalg.norm(np.subtract(base.transfer, x.transfer)), 0.01)
        with self.assertRaises(ValueError):
            measure(self.trace, np.zeros_like(self.reference))

    def test_no_local_inference_default(self):
        with patch.dict(os.environ, {"PILOTBIND_REMOTE": ""}), self.assertRaises(RuntimeError):
            offline_gpu()


def math_nan():
    return float("nan")


class TestStore(unittest.TestCase):
    def test_concurrent_reservations_and_exhaustion(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.sqlite"
            create(p)
            with self.assertRaises(FileExistsError):
                create(p)
            key = verifier_key(p)
            with ThreadPoolExecutor(max_workers=4) as pool:
                ids = list(pool.map(lambda _: reserve(p), range(20)))
            self.assertEqual(sorted(ids), list(range(20)))
            self.assertEqual(reserve(p), 20)
            self.assertEqual(verifier_key(p).k_prng, key.k_prng)
            con = sqlite3.connect(p)
            with con:
                con.execute("UPDATE issuer SET next_id=4294967295")
            con.close()
            self.assertEqual(reserve(p), 2**32 - 1)
            with self.assertRaises(OverflowError):
                reserve(p)
            if os.name == "posix":
                p.chmod(0o644)
                with self.assertRaises(PermissionError):
                    verifier_key(p)

    def test_missing_store_is_not_recreated(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "gone.sqlite"
            with self.assertRaises(ValueError):
                reserve(p)
            self.assertFalse(p.exists())
