"""Single-card implementation of a registered, externally calibrated response rule."""

from __future__ import annotations

from dataclasses import dataclass

from pilotbind.lite.calibration import Calibration
from pilotbind.lite.response import response_decision

from . import shaping

REFERENCE = Calibration(
    fit_digest="898fec5ace222101783d9d25135f84b33c63238478a05c8a905de2cb5434d02d",
    sha256="fdb5bf2d12bee166e1e6e4a3b43302b8caba5c151c746e8589f75e404f2b601d",
)


@dataclass(frozen=True)
class Calibrated(shaping.Measured):
    response: Calibration = REFERENCE
    accept: float = 0.35

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.response, Calibration):
            raise TypeError("Expected an external calibration reference")


def calibrated(variant, *, steps=None, minimum=0.35):
    return Calibrated(
        variant.recipe,
        steps or variant.steps,
        spectrum=getattr(variant, "spectrum", None),
        accept=minimum,
    )


def verdict(raw, variant):
    if isinstance(variant, Calibrated):
        return response_decision(raw, variant.accept, variant.response.resolve())
    return shaping.verdict(raw, variant)


class CalibratedSystem(shaping.MeasuredSystem):
    def __init__(self, method, backend, variant):
        super().__init__(method, backend, variant)
        self.reader.model = variant.response.resolve()

    def classify(self, raw, point=None):
        return verdict(raw, self.variant)[0]


def system_for(method, backend, variant):
    if isinstance(variant, Calibrated):
        return CalibratedSystem(method, backend, variant)
    return shaping.system_for(method, backend, variant)
