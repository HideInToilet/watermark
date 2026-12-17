"""Private, query-only interface for PilotBind Lite."""

from __future__ import annotations

import hmac
import json
import math
from contextlib import closing
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from pilotbind import keys
from pilotbind.images import image512
from pilotbind.recovery.api import LABELS
from pilotbind.recovery.trellis import SignTrellis
from pilotbind.recovery.verified import REPORT, agreement

from .backend import step_map
from .codec import Reader, Recipe, decision
from .codec import issue as render

VERSION = "pilotbind-lite-v1"


@dataclass(frozen=True)
class Policy:
    recipe: Recipe
    steps: int
    guard: bool
    accept: float

    def __post_init__(self):
        step_map(self.steps)
        if (
            type(self.guard) is not bool
            or not isinstance(self.recipe, Recipe)
            or not math.isfinite(self.accept)
            or not REPORT <= self.accept <= 1
            or self.recipe.steps > 100
            or self.max_verify > 50
        ):
            raise ValueError("Invalid Lite operating point or step budget")

    @property
    def max_verify(self):
        return self.steps + 10 * int(self.guard)

    @classmethod
    def from_dict(cls, obj):
        if set(obj) != {"recipe", "steps", "guard", "accept"}:
            raise ValueError("Expected a complete Lite configuration")
        recipe = obj["recipe"]
        if set(recipe) != {"previews", "rates", "strength", "order"}:
            raise ValueError("Unexpected generation parameter")
        return cls(
            Recipe(
                tuple(recipe["previews"]), tuple(recipe["rates"]), recipe["strength"], recipe["order"]
            ),
            obj["steps"],
            obj["guard"],
            obj["accept"],
        )


def deployed():
    data = json.loads(files("pilotbind.lite").joinpath("policy.json").read_text(encoding="utf-8"))
    if set(data) != {"version", "variant"} or data["version"] != VERSION:
        raise ValueError("Unrecognized Lite release")
    return Policy.from_dict(data["variant"])


def _issuer(master):
    """Avoid cross-version acceptance when an existing key store is reused."""
    return hmac.digest(master, VERSION.encode("ascii"), "sha256")


def issue(backend, store: Path, prompt: str):
    """Reserve one index before a single attempt, without trying the reader."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a nonempty prompt")
    policy = deployed()
    master, index = keys._reserve_record(store)
    images = render(backend, SignTrellis(_issuer(master)), [prompt], [index], [None], policy.recipe)
    return index, images[0]


def verify(backend, store: Path, image):
    """No prompt, index, issued image, or lookup table is required."""
    policy = deployed()
    with closing(keys._connect(store, "ro")) as db:
        master, _ = keys._record(db)
    images = [image512(image)]
    paths = backend.verification_path(images, policy.steps)
    reader = Reader(backend, policy.recipe.strength, guard=policy.guard, accept=policy.accept)
    row = reader.score(images, paths, [_issuer(master)])[0]
    label, reason = decision(row, accept=policy.accept, guard=policy.guard)
    return {
        "method": VERSION,
        "verdict": LABELS[label],
        "reason": reason,
        "authenticated_index": row["index_hat"] if label == "W" else None,
        "decoded_index": row["index_hat"],
        "view": row.get("view"),
        "agreement": agreement(row["fused"]) if row.get("fused") else None,
        "scores": row.get("fused", {}),
        "purification_drift": row.get("pc"),
    }
