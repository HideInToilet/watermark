"""Paired preview schedules on a shared sign frame and a single 50-step final draw."""

from __future__ import annotations

from dataclasses import dataclass

from pilotbind.lite import subbands
from pilotbind.lite.codec import Recipe, decision
from pilotbind.lite.response import LinearResponse, ResponseReader, response_decision
from pilotbind.lite.subbands import Spectrum

from .engine import System, Variant, reference_seeds


@dataclass(frozen=True)
class Measured(Variant):
    guard: bool = False
    spectrum: Spectrum | None = None
    response: LinearResponse | None = None

    def __post_init__(self):
        if self.guard is not False or not 12 <= self.steps <= 50 or self.recipe.steps > 100:
            raise ValueError("Invalid measured budget")
        if self.response is not None and not 0.30 <= self.accept <= 1:
            raise ValueError("Invalid content floor")


def verdict(raw, variant):
    model = getattr(variant, "response", None)
    if model is not None:
        return response_decision(raw, variant.accept, model)
    return decision(raw, guard=variant.guard, accept=variant.accept)


class MeasuredSystem(System):
    def __init__(self, method, backend, variant):
        super().__init__(method, backend, variant)
        self.reader = ResponseReader(
            backend, variant.recipe.strength, variant.spectrum, variant.response
        )

    def generate(self, rows, keys):
        if self.variant.spectrum is None:
            return super().generate(rows, keys)
        if len(set(keys)) != 1:
            raise ValueError("Split a batch at an issuer boundary")
        return subbands.issue(
            self.backend,
            self.reader.key(keys[0]),
            [r["text"] for r in rows],
            [r["issue"] for r in rows],
            reference_seeds(keys[0], [r["seed"] for r in rows]),
            self.variant.recipe,
            self.variant.spectrum,
        )

    def classify(self, raw, point=None):
        return verdict(raw, self.variant)[0]


def system_for(method, backend, variant):
    factory = MeasuredSystem if isinstance(variant, Measured) else System
    return factory(method, backend, variant)


BASE = (0.30, 0.45, 0.55, 0.55)
PROTECTED = Spectrum(18, BASE)
ALLOCATED = Spectrum(18, (0.141, 0.296, 0.483, 0.537))
SHORT = Recipe((8, 12), (1.0, 0.85), 0.85, 2)
OPTIONS = {
    "pair20": Measured(SHORT, 20),
    "core18": Measured(SHORT, 20, spectrum=PROTECTED),
    "alloc18": Measured(Recipe((8, 12), SHORT.rates, 1.0, 2), 20, spectrum=ALLOCATED),
    "pair14": Measured(Recipe((6, 8), SHORT.rates, 0.85, 2), 20),
    "core14": Measured(Recipe((6, 8), SHORT.rates, 0.85, 2), 20, spectrum=PROTECTED),
    "core22": Measured(Recipe((5, 7, 10), (1.0, 0.90, 0.70), 0.85, 2), 20, spectrum=PROTECTED),
    "core12": Measured(Recipe((12,), (1.0,), 0.85, 2), 20, spectrum=PROTECTED),
}
