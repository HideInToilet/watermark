"""The confirmation cohort is paired and the public attack has its own full budget."""

from __future__ import annotations

import os
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.budget import panel
from experiments.budget.diagnose import summary
from experiments.budget.engine import (
    BASES,
    CONDITIONS,
    System,
    Variant,
    execute,
    master,
    pixels,
    score_file,
    validate,
)
from experiments.budget.protocol import PANEL, arm, protocol
from experiments.budget.study import window
from experiments.frontier.run import read_cache
from experiments.frontier.suite import ATTACKS, QUERY, digest, load
from pilotbind.lite.codec import Recipe
from pilotbind.trajectory import STEPS


class Clock:
    @staticmethod
    def synchronize():
        pass

    reset_peak_memory_stats = synchronize

    @staticmethod
    def max_memory_allocated():
        return 128


class Probe:
    """Use a constant array with distinct markers for each trajectory length."""

    torch = SimpleNamespace(cuda=Clock)

    def __init__(self):
        self.steps = []
        self.rewrites = []

    def verification_path(self, images, steps):
        self.steps.append(steps)
        a = np.full((4, 64, 64), steps, dtype=np.float32)
        return [dict.fromkeys(STEPS, a) for _ in images]

    def invert(self, images):
        return self.verification_path(images, 50)

    def generate(self, prompts, latents, *, transfer):
        if not (latents == 50).all():
            raise AssertionError("The attacker received a private inversion")
        self.rewrites.append((prompts, transfer))
        return [Image.new("RGB", (512, 512)) for _ in prompts]


class Blind:
    def __init__(self):
        self.keys = []

    def score(self, images, paths, keys):
        self.keys.append(keys)
        return [{"index_hat": None} for _ in images]


class TestCohort(unittest.TestCase):
    def test_disjoint(self):
        data = panel.public()
        self.assertEqual(digest(data), PANEL)
        for part in panel.COUNTS:
            for r in data[part]:
                self.assertNotIn("text", r)
                self.assertNotIn("target", r)
        for source, other in (("test", "tune"), ("negative", "test")):
            tampered = deepcopy(data)
            tampered[source][0]["uid"] = tampered[other][0]["uid"]
            with self.assertRaises(ValueError):
                panel.verify(tampered)
        modified = deepcopy(data)
        modified["test"][0]["text"] = "private"
        with self.assertRaises(ValueError):
            panel.verify(modified)
        with self.assertRaises(ValueError):
            window(data["test"], 0, 499)
        with self.assertRaises(ValueError):
            summary(Path("."), "test", "not_used", None)

    def test_key_balance(self):
        data = panel.public()
        for method in BASES:
            s = [master(method, r) for r in data["test"]]
            w = [master(method, r, True) for r in data["test"]]
            t = {master(method, r) for r in data["tune"]}
            self.assertFalse(set(s) & t)
            self.assertEqual(w, s[20:] + s[:20])
            self.assertEqual(len(set(s)), 25)
            self.assertEqual(set(Counter(s).values()), {20})
            for offset in (0, 500):
                self.assertEqual(
                    Counter(s),
                    Counter(master(method, r) for r in data["negative"][offset : offset + 500]),
                )
        for r in data["test"]:
            self.assertEqual(master("gspp_s", r), master("tripwire_gspp", r))
            self.assertEqual(master("pilotbind", r), master("pilotbind_2p", r))
            self.assertEqual(master("pilotbind", r), master("pilotbind_lite", r))

    def test_points(self):
        plan = protocol()
        self.assertEqual(set(plan["reference_points"]), set(BASES))
        self.assertEqual(len({arm(m)[0] for m in BASES}), len(BASES))
        for point in plan["reference_points"].values():
            self.assertLessEqual(point["null_counts"]["matched"]["pass"], 5)

    def test_public_inversion_and_cache(self):
        rows = [{**r, "target": str(i)} for i, r in enumerate(panel.public()["test"][:4])]
        method = "pilotbind_lite"
        model = Probe()
        variant = Variant(Recipe((28,), (1.0,), 0.8), 32)
        s = System(method, model, variant)
        s.reader = Blind()
        batch = [Image.new("RGB", (512, 512), color=(j, 42, 99)) for j in range(4)]
        tag = "0" * 64
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "test"}),
            patch.object(s, "generate", return_value=batch) as generate,
            patch("builtins.print"),
        ):
            directory = Path(root)
            for _ in range(2):
                execute(s, rows, directory, tag)
            generate.assert_called_once()
            self.assertEqual(model.steps, [32, 50] + [32] * (len(QUERY) - 1))
            self.assertEqual(
                model.rewrites, [([str(i) for i in range(4)], t == "reprompt_sd15") for t in ATTACKS]
            )
            self.assertEqual(s.reader.keys[-1], [master(method, r, True) for r in rows])
            data = validate(load(score_file(directory, method, 0)), method, variant, rows, tag)
            self.assertEqual(len(data["scores"]), 4 * len(CONDITIONS))
            folder = pixels(directory, method, 0, tag)
            for t in QUERY:
                _, paths = read_cache(folder / (t + ".npz"), tag)
                self.assertTrue(all((p[50] == 32).all() for p in paths))
            self.assertNotEqual(data["runtime"]["clean"]["attack_trace"][0], data["scores"][0]["trace"])
            data["scores"][-1]["query"] = "bad"
            data["digest"] = digest({k: v for k, v in data.items() if k != "digest"})
            with self.assertRaises(ValueError):
                validate(data, method, variant, rows, tag)


if __name__ == "__main__":
    unittest.main()
