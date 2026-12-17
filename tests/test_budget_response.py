"""The deployed measurements match the independent retrospective calculation."""

from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import Mock

import numpy as np

from experiments.budget.develop import OPTIONS, stamp
from experiments.budget.engine import master
from experiments.budget.panel import public
from experiments.budget.profile import inputs
from experiments.budget.shaping import system_for, verdict
from pilotbind.lite.response import WIDTH, LinearResponse, features, response_decision
from pilotbind.trajectory import STEPS


def reference(x, signal):
    values = []
    energy = []
    radius = np.hypot(*np.indices((64, 64))).ravel()
    for lo, hi in ((4, 12), (12, 24), (24, 40), (40, 65), (65, 100)):
        mask = (radius >= lo) & (radius < hi)
        for t in (0, 1, 2, 4):
            a = x[t][:, mask]
            b = signal.reshape(4, -1)[:, mask]
            values.append(
                np.round(
                    np.mean(
                        [
                            u @ v / max(1e-8, np.linalg.norm(u) * np.linalg.norm(v))
                            for u, v in zip(a, b, strict=True)
                        ]
                    ),
                    6,
                )
            )
            energy.append(np.log(max(np.round(np.sqrt(np.mean(a**2)), 6), 1e-4)))
    return [1.0, -1.0, 0.4, 0.3, *values, *energy]


class TestResponse(unittest.TestCase):
    def test_blind_statistics(self):
        rng = np.random.default_rng(987)
        for _ in range(7):
            x = rng.normal(size=(5, 4, 4096))
            z = rng.normal(size=16384)
            f = {"sscd": 1.2, "dinov2": -1.1, "local_grid": 0.4, "phys_lf": 0.3}
            np.testing.assert_array_equal(features(f, x, z), reference(x, z))
            with self.assertRaises(ValueError):
                features(f, x[1:], z)

    def test_response_readout(self):
        source = {**public()["tune"][0], "text": "garden"}
        key = master("core18", source)
        other = master("core18", source, True)
        _, _, _, f = inputs(123)
        b = Mock()
        b.preview.side_effect = lambda prompts, z, **kw: list(z)
        b.features.side_effect = lambda ims: [f] * len(ims)
        b.generate.side_effect = lambda prompts, z: list(z)
        b.verification_path.side_effect = lambda ims, n: [dict.fromkeys(STEPS, im) for im in ims]
        model = LinearResponse((0.0,) * WIDTH, 1.0, "a" * 64)
        for name in ("pair20", "core18", "alloc18"):
            v = replace(OPTIONS[name], response=model, accept=0.35)
            s = system_for(name, b, v)
            images = s.generate([source], [key])
            _, rows = s.read(images, [key])
            row = rows[0]
            self.assertEqual(row["index_hat"], source["issue"])
            self.assertEqual(s.classify(row), "W")
            self.assertEqual(verdict(row, v), ("W", "verified"))
            self.assertEqual(len(row["response"]), WIDTH)
            self.assertEqual(s.classify(s.read(images, [other])[1][0]), "N")
            with self.assertRaises(ValueError):
                s.classify({**row, "margin": -1})
            with self.assertRaises(ValueError):
                s.classify({**row, "response": [0] * WIDTH})
            reject = replace(model, intercept=-1)
            self.assertEqual(response_decision({**row, "margin": -1}, 0.35, reject)[0], "U")
            self.assertNotEqual(stamp(name, OPTIONS[name]), stamp(name, v))
            b.purify.assert_not_called()

    def test_signature_compatibility(self):
        self.assertEqual(
            stamp("two16o2", OPTIONS["two16o2"]),
            "33b8a89483037d39f94b408c6414e5859b71942c4717b9b5b7435a29d33b8957",
        )
        with self.assertRaises(ValueError):
            LinearResponse((0.0,) * (WIDTH - 1), 1.0, "1" * 64)
        with self.assertRaises(ValueError):
            LinearResponse((0.0,) * WIDTH, np.inf, "1" * 64)


if __name__ == "__main__":
    unittest.main()
