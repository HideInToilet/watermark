"""Image-level method. The verifier receives no prompt, issued image or expected index."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .blind import Observation, Reader
from .carrier import BlindGSPP
from .channel import Sketch
from .decision import Decision, Policy, decide
from .images import image512
from .keys import issuance_key


@lru_cache(maxsize=1)
def deployed_policy() -> Policy:
    """Immutable packaged operating point shared by issuance and verification."""
    return Policy.load(Path(__file__).with_name("policy.json"))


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
    instance_only = deployed_policy().instance_only
    key, i = issuance_key(store)
    signs = key.encode_signs(i, np.random.default_rng())[0]
    sketch = Sketch(key.k_prng, i)
    draft = backend.generate([prompt], sketch.draft(signs)[None])[0]
    bundle = backend.features([draft], instance_only=instance_only)[0]
    latent = sketch.embed(signs, bundle, instance_only=instance_only)
    return i, backend.generate([prompt], latent[None])[0]


def verify(backend: Any, key: BlindGSPP, policy: Policy, image) -> Verdict:
    """Production decision always includes the consistency and trajectory checks."""
    if policy.instance_only != deployed_policy().instance_only:
        raise ValueError("The supplied calibration uses another descriptor allocation")
    view = image512(image)
    trace = backend.invert([view])[0]

    def describe():
        bundle = backend.features([view], instance_only=policy.instance_only)[0]
        purified = backend.sscd(backend.purify([view]))[0]
        return bundle, purified

    obs = Reader(key, instance_only=policy.instance_only).read_lazy(trace, describe)
    return Verdict(decide(obs, policy), obs)
