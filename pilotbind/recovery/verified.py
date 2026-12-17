"""Content verification with a keyed trellis, fixed-point issuance and time-state readout."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from pilotbind.channel import WEIGHTS, Sketch
from pilotbind.descriptors import drift, unit

from .multitime import equalize, projected_scores, recover, states
from .trellis import SignTrellis

CHANNELS = ("sscd", "dinov2", "local_grid", "phys_lf")
# The readout weights need not equal the amplitude allocation. They sum to one.
READ_WEIGHTS = (0.35, 0.40, 0.15, 0.10)
ACCEPT = 0.57
REPORT = 0.52
RATES = (1.0, 1.0, 0.70, 0.70)


def blend(old, new, amount):
    if not 0 < amount <= 1 or set(new) != set(WEIGHTS):
        raise ValueError("Invalid descriptor update")
    if amount == 1.0:
        return new
    return {k: unit((1 - amount) * old[k] + amount * new[k]) for k in WEIGHTS}


def refine(backend, sketches, signs, prompts, generated, committed, rates):
    for rate in rates:
        observed = backend.features(generated)
        committed = [blend(a, b, rate) for a, b in zip(committed, observed, strict=True)]
        z = np.stack([s.embed(b, f) for s, b, f in zip(sketches, signs, committed, strict=True)])
        generated = backend.generate(prompts, z)
    return generated


def issue(backend, key, prompts, indices, rngs, *, rates=RATES):
    """Use one frame per index and a fixed number of passes. No verification at issuance."""
    if not prompts or len(prompts) != len(indices) or len(prompts) != len(rngs):
        raise ValueError("Unpaired issuer input")
    if not rates or rates[0] != 1.0 or len(set(indices)) != len(indices):
        raise ValueError("Invalid update schedule or duplicate indices")
    signs = [key.encode_signs(i, rng)[0] for i, rng in zip(indices, rngs, strict=True)]
    sketches = [Sketch(key.k_prng, i, cache=True) for i in indices]
    preview = np.stack([s.draft(b) for s, b in zip(sketches, signs, strict=True)])
    draft = backend.generate(prompts, preview)
    return refine(backend, sketches, signs, prompts, draft, [None] * len(draft), rates)


def agreement(scores):
    """Bound cosine estimates before pooling, since weak pilots can produce values above one."""
    x = np.array([scores[k] for k in CHANNELS])
    if not np.isfinite(x).all():
        raise ValueError("Non-finite descriptor estimate")
    return math.fsum(np.clip(x, -1, 1) * READ_WEIGHTS)


def decision(row):
    if row["index_hat"] is None:
        return "N", "no_frame"
    if type(row["index_hat"]) is not int or not 0 <= row["index_hat"] < 2**32:
        raise ValueError("Invalid recovered number")
    read = row["fused"]
    if not read:
        return "U", "low_information"
    if not all(math.isfinite(v) for v in read.values()):
        raise ValueError("Invalid channel measurement")
    pc = row["pc"]
    if not 0 <= pc["cos"] <= 2 or type(pc["bits"]) is not int or not 0 <= pc["bits"] <= 128:
        raise ValueError("Invalid purification measurement")
    if read["signed"] < 5 or read["precision"] < 3:
        return "U", "weak_pilot"
    score = agreement(read)
    if score < REPORT:
        return "F", "content_mismatch"
    if score < ACCEPT:
        return "U", "uncertain_content"
    if row["pc"]["cos"] > 0.20 or row["pc"]["bits"] > 34:
        return "U", "purification_drift"
    return "W", "verified"


class Verifier:
    """Use only public model outputs and the issuer key to read one batch of queries."""

    def __init__(self, backend):
        self.backend = backend
        # Caches are local to this verifier. No descriptor or image is cached.
        self.key = lru_cache(maxsize=12)(SignTrellis)
        self.sketch = lru_cache(maxsize=4)(lambda seed, i: Sketch(seed, i, cache=True))

    def score(self, images, paths, masters):
        if not images or not len(images) == len(paths) == len(masters):
            raise ValueError("Unpaired query input")
        output = [{"index_hat": None} for _ in images]
        good = []
        for j, (path, master) in enumerate(zip(paths, masters, strict=True)):
            x = states(path)
            key = self.key(master)
            frame = recover(key, x)
            if frame is not None:
                good.append((j, x, key.k_prng, frame))
        if not good:
            return output
        batch = [images[j] for j, *_ in good]
        descriptors = self.backend.features(batch)
        clean = self.backend.sscd(self.backend.purify(batch))
        for (j, x, seed, frame), data, y in zip(good, descriptors, clean, strict=True):
            sketch = self.sketch(seed, frame.index)
            ref = sketch.reference(frame.signs)
            fused = equalize(x, ref)
            output[j] = {
                "index_hat": frame.index,
                "view": frame.view,
                "pc": drift(data["sscd"], y),
                "raw": projected_scores(x[-1].ravel(), sketch, frame.signs, data),
                "fused": projected_scores(fused, sketch, frame.signs, data),
            }
        return output
