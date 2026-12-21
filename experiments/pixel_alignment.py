"""Optional one-retry registration experiment for a frozen PilotBind Lite reader.

Only a direct no-frame result permits an alternate read. The position
proposal sees RGB pixels alone. Its cutoff comes from the 48-condition
calibration receipt in the paired geometry study. Validation outside these
conditions requires separate measurement.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, uniform_filter1d

SIZE = 512
CUTOFF = 0.9498020856042642
FOURTH_CUTOFF = 0.9096522180149541
WIDTH_LOSS = np.array([i for i in range(12, 111, 2) if i != 64])
BINS = np.arange(1, SIZE // 2)
PHASE = np.exp(-1j * np.pi * np.arange(SIZE // 2 + 1) / SIZE)
DISTANCE = np.abs(WIDTH_LOSS[:, None] - BINS[None, :])
LOCAL = (DISTANCE >= 2) & (DISTANCE <= 12) & (BINS[None, :] % 64 != 0)
LABELS = frozenset({"Watermarked", "Unwatermarked", "Unverified", "Forged"})


@dataclass(frozen=True)
class Estimate:
    operation: str
    parameter: float
    score: float


def _check(image: Image.Image) -> None:
    if image.mode != "RGB" or image.size != (SIZE, SIZE):
        raise ValueError("Registration requires a 512 by 512 RGB query")


@lru_cache(maxsize=1)
def _supports():
    canvas = Image.new("L", (SIZE, SIZE), 255)
    items = []
    for i in range(-30, 31):
        if abs(i) < 4:
            continue
        deg = i / 2
        mask = np.asarray(canvas.rotate(deg, resample=Image.Resampling.BICUBIC)) == 0
        border = binary_dilation(mask, iterations=2) & ~mask
        items.append((deg, mask, border, int(mask.sum())))
    return tuple(items)


def _rotation(image: Image.Image) -> Estimate | None:
    black = np.asarray(image).max(2) == 0
    count = int(black.sum())
    if count < 400 or count == SIZE * SIZE:
        return None
    best = None
    for deg, support, border, area in _supports():
        if count < area or np.any(support & ~black):
            continue
        contrast = 1.0 - float(black[border].mean())
        if contrast < 0.08:
            continue
        rank = contrast * area / (area + 1000)
        if best is None or rank > best.score:
            best = Estimate("rotation", deg, rank)
    return best


def _axis(values: np.ndarray, order: int = 2) -> np.ndarray:
    pad = order // 2
    v = np.abs(np.diff(values, n=order, axis=0))
    local_scale = uniform_filter1d(v, 13, axis=0, mode="reflect")
    signal = np.zeros(SIZE)
    signal[pad:-pad] = (v / (local_scale + 2 ** (order - 1))).mean(axis=1)
    # Subtract the mean for each position within a period-eight grid.
    grid = signal.reshape(-1, 8)
    grid -= grid.mean(axis=0)
    z = np.fft.rfft(signal) * PHASE
    power = LOCAL * np.abs(z[BINS])[None, :] ** 2
    noise = np.sqrt(power.sum(axis=1) / LOCAL.sum(axis=1))
    return z[WIDTH_LOSS].real / (noise + 1e-5)


def _profile(reader: str) -> tuple[int, float]:
    if reader == "phase":
        return 2, CUTOFF
    if reader == "fourth":
        return 4, FOURTH_CUTOFF
    raise ValueError("Expected either phase or fourth")


def estimate(image: Image.Image, *, reader: str = "phase") -> Estimate | None:
    """Return one inverse warp hypothesis without an issue number or a key."""
    _check(image)
    order, cutoff = _profile(reader)
    angle = _rotation(image)
    if angle is not None:
        return angle
    y = np.asarray(image.convert("L"), dtype=np.float64)
    u, v = _axis(y, order), _axis(y.T, order)
    joint = np.minimum(u, v)
    if order == 4:
        # Weight the weaker axis three times as much as the stronger axis.
        joint = (joint + (u + v) / 2) / 2
    k = int(np.argmax(joint))
    if joint[k] < cutoff:
        return None
    return Estimate("center_crop", int(WIDTH_LOSS[k]), float(joint[k]))


def _restore(image: Image.Image, proposal: Estimate) -> Image.Image:
    if proposal.operation == "rotation":
        import cv2

        center = ((SIZE - 1) / 2,) * 2
        matrix = cv2.getRotationMatrix2D(center, -proposal.parameter, 1.0)
        out = cv2.warpAffine(np.asarray(image), matrix, (SIZE, SIZE), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REFLECT_101)
        return Image.fromarray(out)
    if proposal.operation != "center_crop":
        raise ValueError("No such alignment")
    loss = int(proposal.parameter)
    pad = loss // 2
    center = image.resize((SIZE - loss,) * 2, Image.Resampling.BICUBIC)
    return Image.fromarray(np.pad(np.asarray(center), ((pad, pad), (pad, pad), (0, 0)), mode="reflect"))


def verify_one(image: Image.Image, read: Callable[[Image.Image], dict], *, reader: str = "phase") -> dict:
    """Retain the two verdicts and disclose the total verification work."""
    _check(image)

    _profile(reader)

    def checked(query):
        decision = read(query)
        if not isinstance(decision, dict) or decision.get("verdict") not in LABELS:
            raise ValueError("Expected a PilotBind Lite verdict")
        return decision

    original = checked(image)
    proposal = estimate(image, reader=reader) if original["verdict"] == "Unwatermarked" else None
    final = checked(_restore(image, proposal)) if proposal is not None else original
    return {
        "direct": original,
        "final": final,
        "reads": 1 + int(proposal is not None),
        "proposal": None if proposal is None else {
            "operation": proposal.operation, "parameter": proposal.parameter, "score": proposal.score
        },
    }


def verify(backend, store, image: Image.Image, *, reader: str = "phase") -> dict:
    """Run the optional experiment with a read-only Lite key store."""
    from pilotbind.lite.api import verify as direct

    return verify_one(image, lambda query: direct(backend, store, query), reader=reader)
