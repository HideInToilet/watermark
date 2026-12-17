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
