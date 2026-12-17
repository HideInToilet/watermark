"""Spatial-frequency allocation with a protected low-frequency pilot."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from pilotbind.carrier import dct_to_latent
from pilotbind.channel import RADIUS, SIZE, WEIGHTS, half_normal
from pilotbind.recovery.verified import blend

from .codec import Recipe
from .projection import OrthogonalSketch, parts


@dataclass(frozen=True)
class Spectrum:
    """Lower edge followed by four amplitudes ending at radii 24, 40, 65 and infinity."""

    core: int
    levels: tuple[float, ...]

    def __post_init__(self):
        if (
            type(self.core) is not int
            or not 12 <= self.core <= 20
            or not isinstance(self.levels, tuple)
            or len(self.levels) != 4
            or not all(type(g) in (float, int) and 0 <= g <= 0.70 for g in self.levels)
            or not any(self.levels)
        ):
            raise ValueError("Expected a valid protected radius and four subband amplitudes")

    @cached_property
    def bands(self):
        edges = (0, self.core, 24, 40, 65, math.inf)
        grouped = []
        for i, level in enumerate((0.0, *self.levels)):
            lo, hi = edges[i : i + 2]
            if grouped and grouped[-1][-1] == level:
                lo = grouped.pop()[0]
            grouped.append((lo, hi, level))
        masks = []
        for lo, hi, level in grouped:
            mask = (RADIUS >= lo) & (RADIUS < hi)
            mask.flags.writeable = False
            masks.append((mask, level))
        return tuple(masks)

    @cached_property
    def amplitudes(self):
        levels = sum(m * g for m, g in self.bands)
        levels.flags.writeable = False
        return levels


def embed(sketch, signs, features, strength, spectrum):
    if not 0.3 <= strength <= 1.3 or np.shape(signs) != (SIZE,) or not np.all(np.abs(signs) == 1):
        raise ValueError("Invalid signs or coupling strength")
    x = np.concatenate([math.sqrt(WEIGHTS[k]) * v for k, v in parts(features)])
    r = spectrum.amplitudes * strength
    y = np.sqrt(1 - r**2) * sketch.pilot + r * sketch.rotation.apply(x)
    return dct_to_latent(signs * half_normal(y)).astype(np.float32)


def issue(backend, key, prompts, indices, rngs, recipe, spectrum):
    """All private previews and the final release use a single frame and pilot."""
    if (
        not prompts
        or not len(prompts) == len(indices) == len(rngs)
        or len(set(indices)) != len(indices)
        or not isinstance(recipe, Recipe)
        or not isinstance(spectrum, Spectrum)
    ):
        raise ValueError("Invalid issuance request")
    signs = [key.encode_signs(i, rng)[0] for i, rng in zip(indices, rngs, strict=True)]
    sketches = [OrthogonalSketch(key.k_prng, i) for i in indices]
    z = np.stack([s.draft(b) for s, b in zip(sketches, signs, strict=True)])
    features = [None] * len(signs)
    for n, rate in zip(recipe.previews, recipe.rates, strict=True):
        drafts = backend.preview(prompts, z, steps=n, order=recipe.order)
        updates = backend.features(drafts)
        features = [blend(old, new, rate) for old, new in zip(features, updates, strict=True)]
        z = np.stack(
            [
                embed(s, b, f, recipe.strength, spectrum)
                for s, b, f in zip(sketches, signs, features, strict=True)
            ]
        )
    return backend.generate(prompts, z)


def scores(estimate, sketch, signs, features, strength, spectrum):
    """Estimate gain and noise independently on each constant-amplitude band."""
    if (
        estimate.shape != (SIZE,)
        or not np.isfinite(estimate).all()
        or signs.shape != (SIZE,)
        or not np.all(np.abs(signs) == 1)
        or not 0.3 <= strength <= 1.3
    ):
        raise ValueError("Invalid subband measurement")
    vec = np.zeros(SIZE)
    signed = energy = 0.0
    for mask, g in spectrum.bands:
        amp = g * strength
        p = sketch.pilot[mask]
        z = signs[mask] * estimate[mask]
        u = (z - z.mean()) / (z.std() + 1e-12)
        ss = float(p @ p)
        beta = float(u @ p) / ss
        score = beta * math.sqrt(ss)
        signed += score * math.sqrt(len(z) / SIZE)
        gain = max(beta / math.sqrt(1 - amp**2), 0.0)
        if amp > 0 and score >= 2.5 and gain > 1e-4:
            residual = u - beta * p
            variance = max(1e-4, float(np.mean(residual**2)))
            energy += len(z) * (gain * amp) ** 2 / variance
            vec[mask] = residual * (gain * amp / variance)
    if energy < 1e-4:
        return {}
    coeffs = sketch.rotation.adjoint(vec / energy)
    result = {}
    off = 0
    for k, x in parts(features):
        result[k] = float(coeffs[off : off + x.size] @ x) / math.sqrt(WEIGHTS[k])
        off += x.size
    result["pooled"] = sum(WEIGHTS[k] * result[k] for k in WEIGHTS)
    result.update(precision=math.sqrt(energy), signed=signed)
    return result
