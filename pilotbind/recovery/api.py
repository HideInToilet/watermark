"""Private-key issuance and blind verification with the multi-state reader."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

from pilotbind import keys
from pilotbind.images import image512

from .trellis import SignTrellis
from .verified import Verifier, agreement, decision
from .verified import issue as generate

LABELS = {"N": "Unwatermarked", "F": "Forged", "U": "Unverified", "W": "Watermarked"}


def issue(backend, store: Path, prompt: str):
    """Allocate a fresh number and a system-random frame for one prompt."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a nonempty prompt")
    master, number = keys._reserve_record(store)
    image = generate(backend, SignTrellis(master), [prompt], [number], [None])[0]
    return number, image


def verify(backend, store: Path, image):
    """Verify the query without looking up any issued records or consuming an index."""
    with closing(keys._connect(store, "ro")) as db:
        master, _ = keys._record(db)
    images = [image512(image)]
    raw = Verifier(backend).score(images, backend.invert(images), [master])[0]
    label, reason = decision(raw)
    return {
        "verdict": LABELS[label],
        "reason": reason,
        "authenticated_index": raw["index_hat"] if label == "W" else None,
        "decoded_index": raw["index_hat"],
        "view": raw.get("view"),
        "agreement": agreement(raw["fused"]) if raw.get("fused") else None,
        "scores": raw.get("fused", {}),
        "purification_drift": raw.get("pc"),
    }


def verify_v1(backend, store: Path, image):
    """Decode a v1 issuance with the multi-state header and original content policy."""
    from pilotbind.api import deployed_policy
    from pilotbind.blind import Reader
    from pilotbind.carrier import latent_to_dct
    from pilotbind.decision import decide

    from .legacy import TemporalReaderKey
    from .optics import restore

    policy = deployed_policy()
    key = keys.verifier_key(store)
    view = image512(image)
    trace = backend.invert([view])[0]

    def restored_header():
        return latent_to_dct(backend.invert([restore(view)])[0][50])

    def describe():
        bundle = backend.features([view], instance_only=policy.instance_only)[0]
        purified = backend.sscd(backend.purify([view]))[0]
        return bundle, purified

    wrapped = TemporalReaderKey(key, trace, restored_header)
    obs = Reader(wrapped, instance_only=policy.instance_only).read_lazy(trace, describe)
    result = decide(obs, policy)
    return {
        "verdict": result.verdict,
        "reason": result.reason,
        "authenticated_index": obs.index if result.verdict == LABELS["W"] else None,
        "decoded_index": obs.index,
        "scores": obs.reading.scores if obs.reading else {},
        "purification_drift": obs.pc,
    }
