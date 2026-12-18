"""The short per-source control isolates preview length with no verifier changes."""

import unittest
from dataclasses import replace
from unittest.mock import patch

from experiments.budget import engine, preview, preview_report, quality
from experiments.budget.develop import OPTIONS
from experiments.budget.protocol import ARMS, CANDIDATE


class TestPreview(unittest.TestCase):
    def test_all_shortlisted_recipes(self):
        names = ("one24fast", "pair10", "core14", "three8fast")
        self.assertEqual(len(preview.SCHEDULES), len(names))
        for name in names:
            base = OPTIONS["response_" + name]
            control = preview.adjust(base)
            self.assertEqual(control.steps, base.steps)
            self.assertEqual(control.recipe.steps, 70)
            self.assertEqual(sum(control.recipe.previews), 20)
            self.assertEqual(control.recipe.rates, base.recipe.rates)
            self.assertLessEqual(max(control.recipe.previews), 20)
            self.assertLessEqual(sum(base.recipe.previews), 28)
            self.assertEqual(control.spectrum, base.spectrum)
            self.assertEqual(control.response, base.response)
            self.assertNotIn(preview.CONTROL, ARMS)
            with self.assertRaisesRegex(ValueError, "Only the preview"):
                preview.require_common_reader(base, replace(control, accept=0.4))
            with self.assertRaisesRegex(ValueError, "Only the preview"):
                preview.require_common_reader(base, replace(control, steps=24))
            with self.assertRaisesRegex(ValueError, "Only the preview"):
                preview.require_common_reader(base, base)

    def test_timing_comparison_preserves_device_and_key(self):
        batches = [{"first": i, "device": {"gpu": str(i // 100)}} for i in range(0, 500, 4)]
        keys = [i // 20 for i in range(500)]
        cards = {str(i): i for i in range(5)}
        preview_report.copair(keys, cards, batches, batches)
        bad = [*batches[:-1], {"first": 496, "device": {"gpu": "0"}}]
        for group in (batches[1:], batches[::-1], bad):
            with self.assertRaises(ValueError):
                preview_report.copair(keys, cards, batches, group)
        with self.assertRaises(ValueError):
            preview_report.copair([-1, *keys[1:]], cards, batches, batches)

    def test_shared_issuer_domain(self):
        with patch("experiments.budget.panel.issuer", side_effect=lambda key, r, wrong: (key, wrong)):
            for wrong in (False, True):
                src = {"phase": "test"}
                self.assertEqual(
                    engine.master(CANDIDATE, src, wrong), engine.master(preview.CONTROL, src, wrong)
                )
        with patch("experiments.budget.preview.arm", return_value=("tag", OPTIONS["response_core14"])):
            self.assertEqual(quality.signature(preview.CONTROL), preview.definition())

    def test_no_new_reader_or_schedule(self):
        with self.assertRaises(ValueError):
            preview.adjust(OPTIONS["pair10"])
        with self.assertRaises(ValueError):
            preview.adjust(OPTIONS["response_pair20"])
        with self.assertRaises(ValueError):
            preview.adjust(replace(OPTIONS["response_pair10"], steps=24))


if __name__ == "__main__":
    unittest.main()
