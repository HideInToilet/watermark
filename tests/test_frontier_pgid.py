"""Verification of published PGID-F schedules and the detection-loss verdict."""

import unittest
from unittest.mock import Mock

import numpy as np

from experiments.frontier import pgid, sembind


def matches(n, index=10):
    return {"matches": n, "index_hat": index}


def pair(before, after):
    return {"before": before, "after": after, "index_hat": before["index_hat"]}


class TestPGID(unittest.TestCase):
    def test_short_schedule_order_and_guidance(self):
        events = []

        def up(z, i):
            events.append(("up", i))
            return z + i + 1

        def down(z, i):
            events.append(("down", i))
            return z - 2 * (i + 1)

        endpoint = pgid._refine(0.0, 4, up, down)
        self.assertAlmostEqual(endpoint, 1235.98)
        first = [("up", 0)] + [("down", i) for i in (0, 1, 0, 2, 1, 0)]
        first += [("up", 0)] + [("down", i) for i in (3, 2, 1, 0)]
        self.assertEqual(events, first + [("up", i) for i in range(50)])

    def test_full_schedule_cost_and_independence(self):
        up = Mock(side_effect=lambda z, i: 1.002 * z + 0.02 * (i + 1))
        down = Mock(side_effect=lambda z, i: 0.995 * z - 0.03125 * (i + 1))
        x = np.array([0.5, 2.5, -3.25])
        y = pgid._refine(x, 15, up, down)
        self.assertEqual(up.call_count, 12 + 78 + 50)
        self.assertEqual(down.call_count, 120)
        np.testing.assert_array_equal(y, [pgid._refine(a, 15, up, down) for a in x])
        with self.assertRaises(ValueError):
            pgid._refine(x, 5, up, down)

    def test_detection_loss_only_after_an_initial_detection(self):
        for name, yes, no in (
            ("pgid_gs", matches(182, None), matches(181, None)),
            ("pgid_gspp", matches(167), matches(166)),
            ("pgid_prc", {"decoded": True, "index_hat": 2}, {"decoded": False, "index_hat": None}),
        ):
            self.assertEqual(pgid.classify(name, pair(no, None)), "N")
            self.assertEqual(pgid.classify(name, pair(no, yes)), "N")
            self.assertEqual(pgid.classify(name, pair(yes, no)), "F")
            self.assertEqual(pgid.classify(name, pair(yes, dict(yes, index_hat=5))), "W")
            with self.assertRaises(ValueError):
                pgid.classify(name, pair(yes, None))

    def test_gs_uses_the_same_threshold_for_both_passes(self):
        self.assertEqual(pgid.classify("pgid_gs", pair(matches(256), matches(181))), "F")
        self.assertEqual(pgid.classify("pgid_gs", pair(matches(0), matches(182))), "N")
        self.assertEqual(pgid.classify("pgid_gs", pair(matches(182), matches(182))), "W")
        rows = [pair(matches(112), matches(128)) for _ in range(1000)]
        self.assertEqual(pgid.calibrate("pgid_gs", rows), {"minimum_matches": 113})
        self.assertEqual(pgid.calibrate("pgid_gspp", rows), {"minimum_matches": 113})
        with self.assertRaises(ValueError):
            pgid.calibrate("pgid_gspp", rows[:-1])

    def test_shared_carrier_and_key_survive_a_neutral_projection(self):
        key = bytes(range(32))
        backend = Mock()
        backend.generate.side_effect = lambda _, z: z
        for name, base in pgid.CARRIERS.items():
            adapter = pgid.Adapter(name, backend)
            inputs = (["a"], key, [901], [33])
            latent = adapter.issue(*inputs)
            raw = sembind.Adapter(base, backend).issue(*inputs)
            np.testing.assert_array_equal(latent, raw)
            adapter._project = Mock(return_value=latent)
            traces = [{0: np.zeros_like(raw[0]), 50: raw[0]}]
            row = adapter.score([object()], traces, [key])[0]
            self.assertEqual(row["before"], row["after"])
            self.assertEqual(row["index_hat"], 33 if base != "gs" else None)
            self.assertEqual(pgid.classify(name, row), "W")

    def test_mixed_batches_keep_both_working_points_and_batch_shape(self):
        adapter = pgid.Adapter("pgid_gspp", None)
        keys = [bytes([i]) * 32 for i in range(3)]
        initials = np.arange(3 * 4 * 64 * 64, dtype=np.float32).reshape(3, 4, 64, 64)
        traces = [{0: z, 50: z * 0.5} for z in initials]
        before = [matches(140), matches(159), matches(170)]
        after = [matches(149), matches(163)]
        adapter.carrier.score = Mock(side_effect=[before, after])
        adapter._project = Mock(return_value=initials + 7)
        point = {"minimum_matches": 150}
        adapter.set_point(point)
        rows = adapter.score(["a", "b", "c"], traces, keys)
        np.testing.assert_array_equal(adapter._project.call_args.args[0], initials)
        queried, inverted, chosen = adapter.carrier.score.call_args.args
        self.assertEqual(queried, ["b", "c"])
        self.assertEqual(chosen, keys[1:])
        np.testing.assert_array_equal(inverted[0][50], initials[1] + 7)
        self.assertEqual([pgid.classify("pgid_gspp", r) for r in rows], ["N", "N", "F"])
        self.assertEqual([pgid.classify("pgid_gspp", r, point) for r in rows], ["N", "F", "W"])

    def test_safe_early_exit_and_fail_closed_on_missing_data(self):
        adapter = pgid.Adapter("pgid_gspp", None)
        x = np.zeros((4, 64, 64))
        adapter.carrier.score = Mock(return_value=[matches(124)])
        adapter._project = Mock()
        adapter.set_point({"minimum_matches": 150})
        row = adapter.score([object()], [{0: x, 50: x}], [bytes(32)])[0]
        adapter._project.assert_not_called()
        self.assertIsNone(row["after"])
        with self.assertRaises(ValueError):
            pgid.classify("pgid_gspp", row, {"minimum_matches": 120})
        with self.assertRaises(ValueError):
            adapter.score([object()], [{0: x[0], 50: x}], [bytes(32)])
        with self.assertRaises(ValueError):
            adapter.score([], [], [])
