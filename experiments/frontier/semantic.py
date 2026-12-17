"""Single-image Gumbel selection with the released semantic-entropy encoder.

Reference: Yossef et al., arXiv:2611.23208. See semantic.md for the specific
checkpoint, boundary calibration, published variants and shared-backend changes.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.sd21.assets import file_hash
from pilotbind.images import offline_gpu

SETTINGS = {"semantic8": (8, 4, 0.10), "semantic16": (16, 8, 0.50), "semantic32": (32, 12, 0.75)}
METHODS = tuple(SETTINGS)
CONTROL = "encoder/checkpoint-step-00019840.pt"
EXPECTED = {
    CONTROL: "5e252aa4af18e90bb93c65e6dee80e98070ceea8523e777f0b0dee6b6d41c614",
    "base/config.json": "f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70",
    "base/preprocessor_config.json": "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
    "base/model.safetensors": "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
}


def score(key, code):
    bits = np.asarray(code)
    if not isinstance(key, bytes) or len(key) != 32 or bits.ndim != 1 or not len(bits):
        raise ValueError("Expected a key and a nonempty binary vector")
    if not np.isin(bits, [0, 1]).all():
        raise ValueError("Invalid region")
    msg = b"distortion-free-watermark/score/v1\0" + len(bits).to_bytes(2, "big")
    h = hmac.digest(key, msg + np.packbits(bits.astype(np.uint8)).tobytes(), "sha256")
    return ((int.from_bytes(h[:7], "big") >> 3) + 0.5) / 2**53


@lru_cache(maxsize=1)
def planes():
    # First of the paper's five hyperplane frames, shared across keys and all N.
    h = np.random.default_rng(2026090200).standard_normal((12, 256))
    normalized = h / np.linalg.norm(h, axis=1, keepdims=True)
    normalized.flags.writeable = False
    return normalized


def projection(method, embedding):
    _, width, _ = SETTINGS[method]
    x = np.asarray(embedding, np.float64)
    if x.shape[-1] != 256 or x.ndim not in (1, 2) or not np.isfinite(x).all():
        raise ValueError("Expected normalized, finite embeddings")
    if np.max(np.abs(np.linalg.norm(x, axis=-1) - 1)) > 1e-4:
        raise ValueError("Expected a unit-length vector")
    return x @ planes()[:width].T


def select(method, key, seed, embeddings):
    n, _, _ = SETTINGS[method]
    if np.shape(embeddings) != (n, 256):
        raise ValueError("Expected one independent candidate per draw")
    groups = {}
    for i, bits in enumerate(projection(method, embeddings) >= 0):
        groups.setdefault(tuple(bits), []).append(i)
    utility = [math.log(score(key, code)) / len(members) for code, members in groups.items()]
    stream = hashlib.sha256(f"semantic/selector/{method}/{seed}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(stream[:8], "big"))
    winner = int(rng.choice(np.flatnonzero(utility == np.max(utility))))
    return int(rng.choice(list(groups.values())[winner]))


def read(method, key, embedding):
    p = projection(method, embedding)
    bits = p >= 0
    # Store all radius-one scores. Eligibility is decided by a global delta.
    neighbors = []
    for i in range(len(bits)):
        other = bits.copy()
        other[i] = ~other[i]
        neighbors.append(score(key, other))
    return {"center": score(key, bits), "margins": abs(p).tolist(), "neighbors": neighbors}


def measure(method, raw, delta):
    _, width, _ = SETTINGS[method]
    margins = np.asarray(raw["margins"], float)
    neighbors = np.asarray(raw["neighbors"], float)
    center = float(raw["center"])
    if (
        not 0 <= center <= 1
        or not 0 <= delta <= 1
        or margins.shape != (width,)
        or neighbors.shape != (width,)
        or not np.all((margins >= 0) & (margins <= 1.0001))
        or not np.all((neighbors >= 0) & (neighbors <= 1))
    ):
        raise ValueError("Invalid margin data")
    return float(np.max(neighbors[margins <= delta], initial=center))


def classify(method, row, point=None):
    if point is None or point["method"] != method:
        raise ValueError("Calibrate margins and score before classification")
    value = measure(method, row, point["delta"])
    limit = point["minimum"]
    if limit is None:
        return "N"
    if not 0 <= limit <= 1:
        raise ValueError("Invalid decision threshold")
    return "W" if value >= limit else "N"


def calibrate(method, rows, clean, *, native=False):
    if len(rows) != 1000 or len(clean) != 80 or any(r.get("_task") != "clean" for r in clean):
        raise ValueError("Expected the negative and clean calibration sets")
    _, _, activation = SETTINGS[method]
    minima = sorted(min(s["margins"]) for s in clean)
    n = round(len(clean) * activation)
    delta = float(minima[n - 1])
    if sum(s <= delta for s in minima) != n:
        raise ValueError("Ties in margin calibration")
    negatives = sorted((measure(method, s, delta) for s in rows), reverse=True)
    if native:
        # Most stringent published FPR target. Restrict to observed scores.
        limit = min((s for s in negatives[:10] if s > negatives[10]), default=None)
    else:
        # The common study uses the widest feasible cutoff without splitting ties.
        limit = math.nextafter(negatives[5], math.inf) if negatives[5] < 1 else None
    return {"method": method, "delta": delta, "minimum": limit}


class Encoder:
    def __init__(self, root):
        torch = offline_gpu()
        from transformers import AutoImageProcessor, AutoModel

        for fn, sha in EXPECTED.items():
            if file_hash(root / fn)["sha256"] != sha:
                raise ValueError("Unknown semantic encoder file")
        checkpoint = torch.load(root / CONTROL, map_location="cpu", weights_only=True)
        cfg = checkpoint["config"]
        if (
            cfg["model_id"] != "facebook/dinov2-base"
            or cfg["model_revision"] != "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
            or cfg["variant"] != "lora_mlp"
            or cfg["lora_rank"] != 8
            or cfg["adapted_blocks"] != [8, 9, 10, 11]
            or checkpoint["global_update"] != 19840
        ):
            raise ValueError("Checkpoint configuration does not match the published encoder")
        base = str(root / "base")
        self.processor = AutoImageProcessor.from_pretrained(base, local_files_only=True)
        model = AutoModel.from_pretrained(base, use_safetensors=True, local_files_only=True)
        state = dict(checkpoint["model_state"])

        class LowRank(torch.nn.Module):
            def __init__(self, original, left, right):
                super().__init__()
                self.original = original
                self.register_buffer("left", left)
                self.register_buffer("right", right)

            def forward(self, x):
                linear = torch.nn.functional.linear
                return self.original(x) + linear(linear(x, self.left), self.right)

        for n in cfg["adapted_blocks"]:
            block = model.encoder.layer[n].attention.attention
            for role in ("query", "value"):
                prefix = f"backbone.base_model.model.encoder.layer.{n}.attention.attention.{role}."
                a, b = [state.pop(prefix + f"lora_{s}.default.weight") for s in "AB"]
                if a.shape != (8, 768) or b.shape != (768, 8):
                    raise ValueError("Invalid low-rank projection")
                # The released LoRA scale is alpha/r = 8/8. Evaluation uses no dropout.
                setattr(block, role, LowRank(getattr(block, role), a, b))
        self.head = torch.nn.Sequential(
            torch.nn.Linear(768, 512),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(512, 256),
        )
        self.head.load_state_dict(
            {k.removeprefix("metric_head."): v for k, v in state.items()}, strict=True
        )
        self.head = self.head.eval().to("cuda")
        self.backbone = model.eval().to("cuda")
        self.torch = torch

    def __call__(self, images):
        pixels = self.processor(images=list(images), return_tensors="pt")["pixel_values"].to("cuda")
        with self.torch.inference_mode():
            cls = self.backbone(pixel_values=pixels).last_hidden_state[:, 0]
            return self.torch.nn.functional.normalize(self.head(cls), dim=1).cpu().numpy()


class Adapter:
    def __init__(self, method, backend):
        self.method = method
        self.draws = SETTINGS[method][0]
        self.encoder = Encoder(Path(os.environ["PILOTBIND_SEMANTIC"]))

    def issue_pool(self, key, seeds, candidates):
        if len(candidates) != self.draws or not all(len(v) == len(seeds) for v in candidates):
            raise ValueError("Incomplete unsigned candidate pool")
        embeddings = np.stack([self.encoder(views) for views in candidates])
        return [
            candidates[select(self.method, key, seed, embeddings[:, i])][i]
            for i, seed in enumerate(seeds)
        ]

    def score(self, images, traces, keys):
        # This black-box verifier uses the image alone. The trajectory is for the paired attack.
        if not len(images) == len(traces) == len(keys):
            raise ValueError("Unpaired inputs")
        return [read(self.method, k, v) for k, v in zip(keys, self.encoder(images), strict=True)]
