"""Calibration binding, supervised replay boundaries and serving equivalence."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock, patch

from experiments.budget import calibrated, short_fit
from experiments.budget.develop import OPTIONS, stamp
from experiments.budget.engine import master
from experiments.budget.panel import public
from experiments.budget.profile import inputs
from experiments.budget.protocol import CANDIDATE, protocol
from experiments.budget.select import policy
from experiments.frontier.suite import digest
from pilotbind.lite.api import Policy
from pilotbind.lite.calibration import Calibration
from pilotbind.lite.response import WIDTH, LinearResponse
from pilotbind.trajectory import STEPS


class TestCalibrated(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.file = Path(directory.name) / "measurement.json"
        self.model = LinearResponse((0.0,) * WIDTH, 1.0, "a" * 64)
        self.spec = Calibration(self.model.fit_digest, digest(asdict(self.model)))
        self.file.write_text(json.dumps({"model": asdict(self.model)}), encoding="utf8")

    def test_protocol_and_server_asset(self):
        self.assertEqual(
            digest(protocol()), "6038b753987ccada54bc19731b684c3685c6fd0a79c5dc74456b19aacf3b85a4"
        )
        with patch.dict(os.environ, {"PILOTBIND_LITE_RESPONSE": str(self.file)}):
            self.assertEqual(self.spec.resolve(), self.model)
            with self.assertRaises(ValueError):
                replace(self.spec, sha256="a" * 64).resolve()
            with self.assertRaises(ValueError):
                replace(self.spec, fit_digest="1" * 64).resolve()
        with patch.dict(os.environ, {"PILOTBIND_LITE_RESPONSE": ""}), self.assertRaises(ValueError):
            self.spec.resolve()

    def test_invalid_asset_structure(self):
        for i, value in enumerate(({}, [], {"model": []}, {"model": {"fit_digest": "a" * 64}})):
            f = self.file.with_name(f"unexpected{i}.json")
            f.write_text(json.dumps(value), encoding="utf8")
            with (
                patch.dict(os.environ, {"PILOTBIND_LITE_RESPONSE": str(f)}),
                self.assertRaises(ValueError),
            ):
                self.spec.resolve()

    def test_response_registry(self):
        v = OPTIONS["response_core18"]
        self.assertEqual(v.steps, 20)
        self.assertEqual(v.recipe.steps, 70)
        self.assertEqual(v.spectrum.core, 18)
        p = policy(v)
        self.assertNotIn("weights", json.dumps(p))
        deployed = Policy.from_dict(p["variant"])
        self.assertEqual(asdict(deployed), asdict(v))
        self.assertNotEqual(
            stamp("response_core18", v), stamp("response_core18", replace(v, accept=0.4))
        )
        with self.assertRaises(ValueError):
            replace(deployed, guard=True)
        with self.assertRaises(ValueError):
            replace(deployed, accept=0.29)
        with self.assertRaises(ValueError):
            replace(deployed, response=None)

    def test_ten_step_previews(self):
        for name in ("solo10", "pair10", "weak10"):
            profile = OPTIONS[name]
            bound = OPTIONS["response_" + name]
            self.assertEqual(profile.recipe, bound.recipe)
            self.assertEqual(profile.recipe.steps, 60)
            self.assertEqual((profile.steps, bound.steps), (20, 20))
            self.assertFalse(profile.guard or bound.guard)
            self.assertIsNone(profile.response)
        self.assertEqual(len(OPTIONS["solo10"].recipe.previews), 1)
        self.assertEqual(OPTIONS["pair10"].recipe.previews, (4, 6))
        self.assertEqual(replace(OPTIONS["weak10"].recipe, strength=0.85), OPTIONS["pair10"].recipe)

    def test_bound_reader(self):
        source = {**public()["tune"][0], "text": "forest"}
        b = Mock()
        _, _, _, f = inputs(222)
        b.preview.side_effect = lambda p, z, **kw: list(z)
        b.features.side_effect = lambda imgs: [f] * len(imgs)
        b.generate.side_effect = lambda p, z: list(z)
        b.verification_path.side_effect = lambda ims, n: [dict.fromkeys(STEPS, im) for im in ims]
        with patch.dict(os.environ, {"PILOTBIND_LITE_RESPONSE": str(self.file)}):
            v = replace(OPTIONS["response_core18"], response=self.spec)
            s = calibrated.system_for(CANDIDATE, b, v)
            k = master(CANDIDATE, source)
            images = s.generate([source], [k])
            _, raw = s.read(images, [k])
            self.assertEqual(s.classify(raw[0]), "W")
            self.assertEqual(raw[0]["index_hat"], source["issue"])
            self.assertEqual(raw[0]["margin"], 1.0)
            b.purify.assert_not_called()

    def test_historical_scope(self):
        with self.assertRaises(ValueError):
            short_fit.evaluate(None, None, CANDIDATE, 0, 500, "")
        with self.assertRaises(ValueError):
            short_fit.evaluate(None, None, "pilotbind", 4, 500, "")
        d = {
            "signature": "x",
            "method": "pilotbind",
            "original": "old",
            "first": 0,
            "values": [[None] * 8] * 4,
            "traces": ["0" * 64] * 32,
        }
        record = {**d, "digest": digest(d)}
        self.assertEqual(short_fit.check(record, "x", "pilotbind", 0, "old"), record)
        with self.assertRaises(ValueError):
            short_fit.check(record, "x", "pilotbind", 0, "changed")
        with self.assertRaises(ValueError):
            short_fit.check({**record, "values": []}, "x", "pilotbind", 0, "old")


if __name__ == "__main__":
    unittest.main()
