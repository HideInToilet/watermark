"""A blind pilot response on the existing inversion path, with a fixed linear readout."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from pilotbind.channel import RADIUS
from pilotbind.recovery.multitime import equalize, recover, states
from pilotbind.recovery.trellis import SignTrellis
from pilotbind.recovery.verified import CHANNELS, REPORT, agreement

from . import codec, subbands
from .projection import OrthogonalSketch

RINGS = ((4, 12), (12, 24), (24, 40), (40, 65), (65, math.inf))
BANDS = tuple((RADIUS[:4096] >= a) & (RADIUS[:4096] < b) for a, b in RINGS)
VIEWS = (0, 1, 2, 4)
WIDTH = len(CHANNELS) + 2 * len(BANDS) * len(VIEWS)


def features(content, x, reference):
    """Four cosines followed by pilot correlation and log RMS at each band and time."""
    if x.shape != (5, 4, 4096) or reference.shape != (16384,):
        raise ValueError("Unexpected trajectory shape")
    y = x[list(VIEWS)]
    ref = reference.reshape(4, 4096)
    corr = []
    scales = []
    for mask in BANDS:
        u, v = y[:, :, mask], ref[:, mask]
        norm = np.linalg.norm(u, axis=2) * np.linalg.norm(v, axis=1)[None, :]
        cc = np.sum(u * v[None, :, :], axis=2) / np.maximum(norm, 1e-8)
        corr.extend(np.round(np.mean(cc, axis=1), 6))
        rms = np.round(np.sqrt(np.mean(u * u, axis=(1, 2))), 6)
        scales.extend(np.log(np.maximum(rms, 1e-4)))
    a = np.clip([content[k] for k in CHANNELS], -1.0, 1.0)
    out = np.concatenate((a, corr, scales))
    if out.shape != (WIDTH,) or not np.isfinite(out).all():
        raise ValueError("Invalid response measurement")
    return out


@dataclass(frozen=True)
class LinearResponse:
    weights: tuple[float, ...]
    intercept: float
    fit_digest: str

    def __post_init__(self):
        if (
            not isinstance(self.weights, tuple)
            or len(self.weights) != WIDTH
            or not all(math.isfinite(x) for x in self.weights)
            or not math.isfinite(self.intercept)
            or len(self.fit_digest) != 64
            or any(k not in "0123456789abcdef" for k in self.fit_digest)
        ):
            raise ValueError("Invalid response coefficients")

    def margin(self, inputs):
        values = np.asarray(inputs, float)
        if values.shape != (WIDTH,) or not np.isfinite(values).all():
            raise ValueError("Invalid decision vector")
        result = self.intercept + float(values @ self.weights)
        if not math.isfinite(result):
            raise ValueError("Invalid response margin")
        return result


def response_decision(row, minimum, model):
    """Require a valid frame, pilot, content floor and nonnegative calibrated margin."""
    if not 0.3 <= minimum <= 1.0 or not isinstance(model, LinearResponse):
        raise ValueError("Invalid operating point")
    index = row["index_hat"]
    if index is None:
        return "N", "no_frame"
    if type(index) is not int or not 0 <= index < 2**32:
        raise ValueError("Invalid issue number")
    read = row["fused"]
    if not read:
        return "U", "low_information"
    if not all(math.isfinite(x) for x in read.values()):
        raise ValueError("Non-finite response")
    vector = row["response"]
    if not np.array_equal(np.clip([read[k] for k in CHANNELS], -1.0, 1.0), vector[:4]):
        raise ValueError("Response disagrees with the content measurement")
    margin = model.margin(vector)
    if not math.isclose(row["margin"], margin, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError("Inconsistent response margin")
    if read["signed"] < 5 or read["precision"] < 3:
        return "U", "weak_pilot"
    score = agreement(read)
    if score < minimum:
        return "F", "content_mismatch"
    if margin < 0:
        if score < REPORT:
            return "F", "content_mismatch"
        return "U", "channel_uncertain"
    return "W", "verified"


class ResponseReader:
    """Measure only the query, its inversion and the blind frame recovered under the key."""

    def __init__(self, backend, strength, spectrum=None, model=None):
        self.backend = backend
        self.strength = strength
        self.spectrum = spectrum
        self.model = model
        self.key = lru_cache(maxsize=32)(SignTrellis)

    def score(self, images, traces, keys):
        if not images or not len(images) == len(traces) == len(keys):
            raise ValueError("Unpaired queries")
        output = [{"index_hat": None} for _ in images]
        pending = []
        for j, (path, master) in enumerate(zip(traces, keys, strict=True)):
            x = states(path)
            key = self.key(master)
            frame = recover(key, x)
            if frame is not None:
                pending.append((j, x, key.k_prng, frame))
        if not pending:
            return output
        descriptors = self.backend.features([images[j] for j, *_ in pending])
        for (j, x, seed, frame), data in zip(pending, descriptors, strict=True):
            sketch = OrthogonalSketch(seed, frame.index)
            ref = sketch.reference(frame.signs)
            fused = equalize(x, ref)
            args = (fused, sketch, frame.signs, data, self.strength)
            read = (
                codec.scores(*args) if self.spectrum is None else subbands.scores(*args, self.spectrum)
            )
            row = {"index_hat": frame.index, "view": frame.view, "fused": read}
            if read:
                z = features(read, x, ref)
                row["response"] = z.tolist()
                if self.model is not None:
                    row["margin"] = self.model.margin(z)
            output[j] = row
        return output
