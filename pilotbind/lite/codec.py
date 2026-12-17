"""PilotBind Lite issuer, blind reader and operating point."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from pilotbind.carrier import dct_to_latent
from pilotbind.channel import BANDS, GAMMA, SIZE, WEIGHTS, half_normal
from pilotbind.descriptors import drift
from pilotbind.recovery.multitime import equalize, recover, states
from pilotbind.recovery.trellis import SignTrellis
from pilotbind.recovery.verified import ACCEPT, REPORT, agreement, blend

from .projection import OrthogonalSketch, parts


@dataclass(frozen=True)
class Recipe:
    previews: tuple[int, ...]
    rates: tuple[float, ...]
    strength: float
    order: int = 1

    def __post_init__(self):
        if (
            not self.previews
            or len(self.rates) != len(self.previews)
            or self.rates[0] != 1.0
            or any(type(k) is not int or k < 4 or k > 50 for k in self.previews)
            or any(not 0 < r <= 1 for r in self.rates)
            or self.order not in (1, 2)
            or not 0.3 <= self.strength <= 1.3
        ):
            raise ValueError("Invalid pilot refinement schedule")

    @property
    def steps(self):
        return sum(self.previews) + 50


def embed(sketch, signs, features, strength):
    if strength == 1:
        return sketch.embed(signs, features)
    if not 0.3 <= strength <= 1.3 or np.shape(signs) != (SIZE,) or not np.all(np.abs(signs) == 1):
        raise ValueError("Unexpected signing configuration")
    x = np.concatenate([math.sqrt(WEIGHTS[k]) * v for k, v in parts(features)])
    mix = sketch.rotation.apply(x)
    coefficients = GAMMA * strength
    g = np.sqrt(1.0 - coefficients**2) * sketch.pilot + coefficients * mix
    return dct_to_latent(signs * half_normal(g)).astype(np.float32)


def issue(backend, key, prompts, indices, rngs, recipe):
    if (
        not prompts
        or not len(prompts) == len(indices) == len(rngs)
        or len(set(indices)) != len(indices)
        or not isinstance(recipe, Recipe)
    ):
        raise ValueError("Unpaired issuance request")
    signs = [key.encode_signs(i, rng)[0] for i, rng in zip(indices, rngs, strict=True)]
    sketches = [OrthogonalSketch(key.k_prng, i) for i in indices]
    z = np.stack([s.draft(b) for s, b in zip(sketches, signs, strict=True)])
    features = [None] * len(signs)
    for steps, rate in zip(recipe.previews, recipe.rates, strict=True):
        images = backend.preview(prompts, z, steps=steps, order=recipe.order)
        updates = backend.features(images)
        features = [blend(old, new, rate) for old, new in zip(features, updates, strict=True)]
        z = np.stack(
            [embed(s, b, f, recipe.strength) for s, b, f in zip(sketches, signs, features, strict=True)]
        )
    return backend.generate(prompts, z)


def scores(estimate, sketch, signs, features, strength):
    """Read all four projections by bringing one residual back through the adjoint."""
    if (
        estimate.shape != (SIZE,)
        or not np.isfinite(estimate).all()
        or signs.shape != (SIZE,)
        or not np.all(np.abs(signs) == 1)
        or not 0.3 <= strength <= 1.3
    ):
        raise ValueError("Unexpected readout")
    signed = energy = 0.0
    vec = np.zeros(SIZE)
    for _, mask, g in BANDS:
        amp = g * strength
        pilot = sketch.pilot[mask]
        z = signs[mask] * estimate[mask]
        u = (z - z.mean()) / (z.std() + 1e-12)
        ss = float(pilot @ pilot)
        beta = float(u @ pilot) / ss
        score = beta * math.sqrt(ss)
        signed += score * math.sqrt(len(z) / SIZE)
        gain = max(beta / math.sqrt(1 - amp**2), 0.0)
        if amp > 0 and score >= 2.5 and gain > 1e-4:
            residual = u - beta * pilot
            variance = max(1e-4, float(np.mean(residual**2)))
            energy += len(z) * (gain * amp) ** 2 / variance
            vec[mask] = residual * (gain * amp / variance)
    if energy < 1e-4:
        return {}
    coefficients = sketch.rotation.adjoint(vec / energy)
    result = {}
    off = 0
    for k, x in parts(features):
        result[k] = float(coefficients[off : off + x.size] @ x) / math.sqrt(WEIGHTS[k])
        off += x.size
    result["pooled"] = sum(WEIGHTS[k] * result[k] for k in WEIGHTS)
    result.update(precision=math.sqrt(energy), signed=signed)
    return result


def decision(row, *, accept=ACCEPT, guard=True):
    if not REPORT <= accept <= 1:
        raise ValueError("Invalid operating point")
    if row["index_hat"] is None:
        return "N", "no_frame"
    if type(row["index_hat"]) is not int or not 0 <= row["index_hat"] < 2**32:
        raise ValueError("Invalid issue number")
    data = row["fused"]
    if not data:
        return "U", "low_information"
    if not all(math.isfinite(x) for x in data.values()):
        raise ValueError("Non-finite readout")
    if data["signed"] < 5 or data["precision"] < 3:
        return "U", "weak_pilot"
    score = agreement(data)
    if score < REPORT:
        return "F", "content_mismatch"
    if score < accept:
        return "U", "uncertain_content"
    if guard:
        pc = row["pc"]
        if not 0 <= pc["cos"] <= 2 or type(pc["bits"]) is not int or not 0 <= pc["bits"] <= 128:
            raise ValueError("Invalid consistency check")
        if pc["cos"] > 0.2 or pc["bits"] > 34:
            return "U", "purification_drift"
    return "W", "verified"


class Reader:
    """Handle only the query, its inversion and its issuer's key."""

    def __init__(self, backend, strength, *, guard=True, accept=ACCEPT):
        self.backend = backend
        self.strength = strength
        self.guard = guard
        self.accept = accept
        self.key = lru_cache(maxsize=32)(SignTrellis)

    def score(self, images, traces, keys):
        if not images or not len(images) == len(traces) == len(keys):
            raise ValueError("Unpaired queries")
        output = [{"index_hat": None} for _ in images]
        seen = []
        for j, (path, master) in enumerate(zip(traces, keys, strict=True)):
            x = states(path)
            key = self.key(master)
            frame = recover(key, x)
            if frame is not None:
                seen.append((j, x, key.k_prng, frame))
        if not seen:
            return output
        batch = [images[j] for j, *_ in seen]
        features = self.backend.features(batch)
        pending = []
        for (j, x, secret, frame), data in zip(seen, features, strict=True):
            s = OrthogonalSketch(secret, frame.index)
            fused = equalize(x, s.reference(frame.signs))
            output[j] = {
                "index_hat": frame.index,
                "view": frame.view,
                "fused": scores(fused, s, frame.signs, data, self.strength),
            }
            if self.guard and decision(output[j], accept=self.accept, guard=False)[0] == "W":
                pending.append((j, data["sscd"]))
        if pending:
            cleaned = self.backend.purify([images[j] for j, _ in pending])
            for (j, v), desc in zip(pending, self.backend.sscd(cleaned), strict=True):
                output[j]["pc"] = drift(v, desc)
        return output
