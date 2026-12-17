"""Shared-carrier controls and repeated-input checks for the extended GS++ panel."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.frontier import pilotgs, sembind, tripwire, witness
from experiments.frontier.expanded import entire, verify
from experiments.frontier.inputs import panel
from experiments.frontier.suite import (
    FAMILY,
    GS_FOCUS,
    LARGE,
    family,
    issuer_key,
    population,
    size,
)
from pilotbind.trajectory import STEPS


def descriptors():
    r = np.random.default_rng(71)
    return {
        "sscd": r.normal(size=32),
        "dinov2": r.normal(size=48),
        "local_grid": r.normal(size=(16, 32)),
        "phys_lf": r.normal(size=18),
    }


class Signals:
    """Synthetic, exact latent transport without any diffusion model."""

    def generate(self, prompts, latents):
        return list(latents)

    def features(self, images):
        return [descriptors() for _ in images]

    def purify(self, views):
        return views

    def sscd(self, views):
        return [descriptors()["sscd"] for _ in views]


def masker(_):
    return lambda images: np.tile(np.arange(1024) % 2, (len(images), 1))


class TestExtendedPanel(unittest.TestCase):
    def test_disjoint_nested_panels(self):
        rows = entire()
        self.assertEqual(rows[:200], panel()["test"])
        self.assertEqual(len(rows), 500)
        self.assertEqual(Counter(v["dataset"] for v in rows), {"val": 250, "SDP": 250})
        self.assertEqual(len({v["key"] for v in rows}), 25)
        for m in FAMILY:
            self.assertEqual(len(population(m, "test")), 500 if m in LARGE else 200)
        corrupted = [dict(v) for v in rows[200:]]
        corrupted[-1]["target_uid"] = rows[177]["target_uid"]
        with self.assertRaises(ValueError):
            verify(corrupted)
        with self.assertRaises(ValueError):
            verify(rows[201:])

    def test_shared_and_wrong_issuers(self):
        for r in [*entire(), *panel()["cal"]]:
            k = issuer_key("gspp", r)
            other = issuer_key("gspp", r, wrong=True)
            self.assertNotEqual(k, other)
            self.assertEqual({issuer_key(m, r) for m in GS_FOCUS}, {k})
            self.assertEqual({issuer_key(m, r, wrong=True) for m in GS_FOCUS}, {other})
            self.assertNotEqual(k, issuer_key("pilotbind", r))
        for m in FAMILY:
            issued = {issuer_key(m, r) for r in population(m, "test")}
            unmarked = panel()["null_test"]
            self.assertEqual(len(issued), size(m) // 20)
            for split in (unmarked[:500], unmarked[500:]):
                counts = Counter(issuer_key(m, r) for r in split)
                self.assertEqual(set(counts), issued)
                self.assertEqual(set(counts.values()), {500 // len(issued)})
            self.assertFalse({issuer_key(m, r) for r in panel()["null_cal"]} & issued)

    def test_recorded_inputs_and_real_sign_layer(self):
        rows = entire()[480:484]
        masters = [issuer_key("gspp", v) for v in rows]
        numbers = [v["issue"] for v in rows]
        seeds = [v["seed"] for v in rows]
        same = {}
        with tempfile.TemporaryDirectory() as tmp:
            for m in witness.ISSUERS:
                probe = witness.Capture(Signals())
                with patch.object(sembind, "Masker", masker), patch.object(tripwire, "_masker", masker):
                    emitter = family(m).Adapter(m, probe)
                signed = emitter.issue(["scene"] * 4, masters[0], seeds, numbers)
                path = Path(tmp) / f"{m}.json"
                captures = probe.finish(m, rows, path, cached=False)
                self.assertFalse(probe.samples)
                self.assertEqual(captures, probe.finish(m, rows, path, cached=True))
                same[m] = [v[0].copy() for v in captures]
                if m == "pilotbind_gspp":
                    reader = pilotgs.Adapter(m, Signals())
                    trace = [{step: v for step in STEPS} for v in signed]
                    results = reader.score(signed, trace, masters)
                    self.assertEqual([v["index_hat"] for v in results], numbers)
                    self.assertEqual([pilotgs.classify(m, v) for v in results], ["W"] * 4)
                    wrong = [issuer_key("gspp", r, wrong=True) for r in rows]
                    alt = reader.score(signed, trace, wrong)
                    self.assertEqual([pilotgs.classify(m, v) for v in alt], ["N"] * 4)
                captures[0][0]["signs"] = "f" * 64
                with self.assertRaises(ValueError):
                    witness.verify(m, rows[0], captures[0], witness.carrier(rows[0]))
        for m in witness.ISSUERS:
            self.assertEqual(same[m], same["gspp"])


if __name__ == "__main__":
    unittest.main()
