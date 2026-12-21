"""Model-free checks of the optional one-retry query policy."""
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from experiments import pixel_alignment as px


def frame(verdict):
    return {"verdict": verdict, "decoded_index": None}


class PixelAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(352)
        cls.raw = Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8))

    def resample(self, lost):
        i = lost // 2
        return self.raw.crop((i, i, 512 - i, 512 - i)).resize(self.raw.size, Image.Resampling.BICUBIC)

    def test_no_retry_for_other_decisions(self):
        for category in ("Watermarked", "Unverified", "Forged"):
            decision = frame(category)
            read = Mock(return_value=decision)
            with patch.object(px, "estimate", side_effect=AssertionError):
                result = px.verify_one(self.raw, read)
            self.assertEqual(read.call_count, 1)
            self.assertIsNone(result["proposal"])
            self.assertEqual(result["reads"], 1)
            self.assertIs(result["final"], decision)

    def test_selected_candidate_and_original_both_reported(self):
        query = self.resample(52)
        untouched = query.tobytes()
        for verdict in sorted(px.LABELS):
            read = Mock(side_effect=[frame("Unwatermarked"), frame(verdict)])
            result = px.verify_one(query, read)
            self.assertEqual(result["reads"], 2)
            self.assertEqual(result["direct"]["verdict"], "Unwatermarked")
            self.assertEqual(result["final"]["verdict"], verdict)
            self.assertEqual(result["proposal"]["parameter"], 52)
            self.assertEqual(read.call_count, 2)
            image = read.call_args_list[-1].args[0]
            self.assertEqual(image.size, query.size)
            self.assertEqual(query.tobytes(), untouched)

    def test_reject_invalid_input_or_output(self):
        for image in (self.raw.convert("L"), self.raw.resize((512, 511))):
            with self.assertRaises(ValueError):
                px.verify_one(image, Mock(side_effect=AssertionError))
        for bad in (None, {}, {"verdict": "unknown"}):
            with self.assertRaises(ValueError):
                px.verify_one(self.raw, Mock(return_value=bad))
        with self.assertRaises(ValueError):
            px.verify_one(self.resample(80), Mock(side_effect=[frame("Unwatermarked"), {}]))

    def test_uniform_frames_decline(self):
        for color in (0, 15, 255):
            query = Image.new("RGB", self.raw.size, (color,)*3)
            self.assertIsNone(px.estimate(query))
            read = Mock(return_value=frame("Unwatermarked"))
            self.assertEqual(px.verify_one(query, read)["reads"], 1)
            self.assertEqual(read.call_count, 1)

    def test_center_width_estimation(self):
        for lost in (26, 38, 52, 88, 102):
            result = px.estimate(self.resample(lost))
            self.assertEqual(result.operation, "center_crop")
            self.assertEqual(result.parameter, lost)
            self.assertGreater(result.score, px.CUTOFF)
        self.assertNotIn(64, px.WIDTH_LOSS)

    def test_supported_corner_shapes(self):
        for deg in (-14., -6.5, 5., 9.5, 12.):
            query = Image.new("RGB", self.raw.size, "white").rotate(deg, Image.Resampling.BICUBIC)
            result = px.estimate(query)
            self.assertEqual((result.operation, result.parameter), ("rotation", deg))

    def test_extra_read_failure_propagates(self):
        with self.assertRaisesRegex(RuntimeError, "reader unavailable"):
            px.verify_one(self.resample(38), Mock(side_effect=[
                frame("Unwatermarked"), RuntimeError("reader unavailable")
            ]))

    def test_fourth_profile_reference(self):
        from scipy.ndimage import uniform_filter1d

        for lost in (26, 52, 102):
            query = self.resample(lost)
            img = np.asarray(query.convert("L"), dtype=float)
            scores = []
            for axis in (img, img.T):
                d = axis
                for _ in range(4):
                    d = np.diff(d, axis=0)
                a = np.abs(d)
                line = (a / (8 + uniform_filter1d(a, size=13, axis=0, mode="reflect"))).mean(1)
                x = np.pad(line, (2, 2))
                for i in range(8):
                    x[i::8] -= x[i::8].mean()
                z = np.fft.rfft(x)
                f = []
                for k in px.WIDTH_LOSS:
                    near = [i for i in range(1, 256) if 2 <= abs(i - k) <= 12 and i % 64]
                    power = np.sqrt(np.mean(np.abs(z[near]) ** 2))
                    f.append((z[k] * np.exp(-1j * np.pi * k / 512)).real / (power + 1e-5))
                scores.append(np.array(f))
            expected = np.mean(scores, axis=0) - np.abs(scores[0] - scores[1]) / 4
            result = px.estimate(query, reader="fourth")
            self.assertEqual(result.parameter, lost)
            self.assertEqual(result.parameter, px.WIDTH_LOSS[np.argmax(expected)])
            self.assertAlmostEqual(result.score, expected.max(), places=11)

    def test_custom_reader_preserves_original_verdict(self):
        query = self.resample(52)
        for verdict in ("Watermarked", "Unverified", "Forged"):
            read = Mock(return_value=frame(verdict))
            result = px.verify_one(query, read, reader="fourth")
            self.assertEqual(result["reads"], 1)
            self.assertEqual(read.call_count, 1)
            self.assertEqual(result["final"]["verdict"], verdict)
        read = Mock(side_effect=[frame("Unwatermarked"), frame("Forged")])
        result = px.verify_one(query, read, reader="fourth")
        self.assertEqual((read.call_count, result["reads"]), (2, 2))
        self.assertEqual(result["final"]["verdict"], "Forged")

    def test_reader_choice_and_cutoffs(self):
        self.assertEqual(px.FOURTH_CUTOFF, 0.9096522180149541)
        self.assertEqual(px.CUTOFF, 0.9498020856042642)
        query = self.resample(52)
        self.assertEqual(px.estimate(query), px.estimate(query, reader="phase"))
        read = Mock(side_effect=AssertionError)
        with self.assertRaises(ValueError):
            px.verify_one(query, read, reader="unknown")
        self.assertFalse(read.called)
        for reader in ("phase", "fourth"):
            self.assertIsNone(px.estimate(Image.new("RGB", (512, 512), "white"), reader=reader))


if __name__ == "__main__":
    unittest.main()
