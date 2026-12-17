"""Controlled PilotBind content binding on the unchanged spatial GS++ sign layer."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.special import erf, ndtri

from pilotbind.channel import GAMMA, SIZE, WEIGHTS, Sketch, half_normal
from pilotbind.descriptors import drift
from pilotbind.recovery.multitime import equalize, projected_scores
from pilotbind.recovery.verified import decision
from pilotbind.trajectory import STEPS

from .sembind import _latent
from .sembind_signs import GS_LIMIT, derive, get_sign_layer
from .tripwire import Field

METHODS = ("pilotbind_gspp",)
POLICY = {"minimum_matches": GS_LIMIT, "policy": "pilotbind-spatial-gspp"}


def classify(method, row, point=None):
    if method not in METHODS or (point is not None and point != POLICY):
        raise ValueError("Unrecognized GS++ readout")
    if not 0 <= row["gs_matches"] <= 256 or (
        (row["gs_matches"] >= GS_LIMIT) != (row["index_hat"] is not None)
    ):
        raise ValueError("Inconsistent sign-layer evidence")
    return decision(row)[0]


def calibrate(method, rows):
    if len(rows) != 1000 or method not in METHODS:
        raise ValueError("Expected the complete GS++ negative panel")
    return dict(POLICY)


class SpatialSketch(Sketch):
    """Use the carrier's own keyed magnitudes as the pilot, without rotating its signs."""

    def __init__(self, key, index, *, cache=True):
        super().__init__(derive(key, b"pilotbind/gspp/projection"), index, cache=cache)
        self.magnitudes = Field.from_key(key, index).reference
        cdf = erf(self.magnitudes / math.sqrt(2))
        self.pilot = ndtri(np.clip(cdf, 1e-12, 1.0 - 1e-12))

    def reference(self, signs):
        return signs * self.magnitudes

    def draft(self, signs):
        return self.reference(signs).reshape(4, 64, 64)

    def embed(self, signs, bundle, *, instance_only=False):
        if instance_only or not np.all(np.abs(signs) == 1):
            raise ValueError("Expected the indexed four-channel binding")
        _, _, signal = self._project(bundle, WEIGHTS)
        g = np.sqrt(1.0 - GAMMA**2) * self.pilot + GAMMA * signal
        return (signs * half_normal(g)).reshape(4, 64, 64)


def spatial_states(trace):
    if set(trace) != set(STEPS):
        raise ValueError("Incomplete shared inversion")
    x = np.stack([trace[s] for s in STEPS]).astype(np.float64)
    if x.shape != (len(STEPS), 4, 64, 64) or not np.isfinite(x).all():
        raise ValueError("Invalid spatial trajectory")
    return x.reshape(len(STEPS), 4, SIZE // 4)


class Adapter:
    """Two renders, the shared GS++ draft, and exactly one GS++ sign decision."""

    def __init__(self, method, backend):
        if method not in METHODS:
            raise ValueError("Unrecognized GS++ control")
        self.backend = backend
        self.sketch = lru_cache(maxsize=4)(SpatialSketch)

    def issue(self, prompts, key, seeds, indices):
        if (
            not prompts
            or len(prompts) != len(seeds)
            or len(indices) != len(prompts)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError("Unpaired GS++ control batch")
        z = np.stack([_latent("gspp", key, s, i) for s, i in zip(seeds, indices, strict=True)])
        draft = self.backend.generate(prompts, z)
        features = self.backend.features(draft)
        watermarked = np.stack(
            [
                self.sketch(key, i).embed(np.sign(v.ravel()), d)
                for i, v, d in zip(indices, z, features, strict=True)
            ]
        )
        return self.backend.generate(prompts, watermarked)

    def score(self, images, traces, keys):
        if not images or not len(images) == len(keys) == len(traces):
            raise ValueError("Unpaired GS++ verification inputs")
        results, good = [], []
        for j, (trace, key) in enumerate(zip(traces, keys, strict=True)):
            x = spatial_states(trace)
            outcome = get_sign_layer("gspp", key).decode_blind(x[-1].ravel())
            idx = outcome["index_hat"]
            results.append({"index_hat": idx, "gs_matches": outcome["gs_matches"]})
            if idx is not None:
                good.append((j, x, key, idx, outcome["sigma_hat"]))
        if good:
            batch = [images[j] for j, *_ in good]
            features = self.backend.features(batch)
            purified = self.backend.sscd(self.backend.purify(batch))
            for (j, x, key, idx, signs), data, vector in zip(good, features, purified, strict=True):
                sketch = self.sketch(key, idx)
                fused = equalize(x, sketch.reference(signs))
                results[j].update(
                    pc=drift(data["sscd"], vector),
                    raw=projected_scores(x[-1].ravel(), sketch, signs, data),
                    fused=projected_scores(fused, sketch, signs, data),
                )
        return results
