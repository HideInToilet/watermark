"""Image-level method. The verifier receives no prompt, issued image or expected index."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .blind import Observation, Reader
from .carrier import BlindGSPP
from .channel import Sketch
from .decision import Decision, Policy, decide
from .images import image512
from .keys import reserve, verifier_key


@dataclass(frozen=True)
class Verdict:
    decision: Decision
    observation: Observation

    def summary(self) -> dict:
        r = self.observation.reading
        return {
            "verdict": self.decision.verdict,
            "reason": self.decision.reason,
            "index": self.observation.index,
            "scores": r.scores if r else {},
            "local_similarity": list(r.cells) if r else [],
        }


def issue(backend: Any, store: Path, prompt: str):
    """Issue a lossless RGB release using a fresh committed index."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a nonempty prompt")
    key = verifier_key(store)
    i = reserve(store)
    signs = key.encode_signs(i, np.random.default_rng())[0]
    sketch = Sketch(key.k_prng, i)
    draft = backend.generate([prompt], sketch.draft(signs)[None])[0]
    bundle = backend.features([draft])[0]
    latent = sketch.embed(signs, bundle)
    return i, backend.generate([prompt], latent[None])[0]


def verify(backend: Any, key: BlindGSPP, policy: Policy, image) -> Verdict:
    """Production decision always includes the consistency and trajectory checks."""
    if policy.instance_only:
        raise ValueError("An ablation policy cannot be used for main verification")
    view = image512(image)
    trace = backend.invert([view])[0]
    try:
        bundle = backend.features([view])[0]
        purified = backend.sscd(backend.purify([view]))[0]
    except ValueError:
        obs = Observation("degenerate_features")
    else:
        obs = Reader(key).read(trace, bundle, purified)
    return Verdict(decide(obs, policy), obs)
