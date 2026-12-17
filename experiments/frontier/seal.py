"""SEAL, ICCV 2025, Algorithms 1–3, on the shared SD 2.1 backend.

"seal" uses the paper's per-issuer salt. "seal42" checks the public sampler
with its fixed seed. Both detect a zero-bit watermark and return W or N.
See seal.md for the release, input assets and explicit implementation choices.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from collections import OrderedDict
from pathlib import Path

import numpy as np

from pilotbind.images import Backend, offline_gpu

from .controls import unmarked

METHODS = ("seal", "seal42")
PATCHES = 1024
BITS = 7
DIM = 768
TAU = 2.3
NATIVE = 12


def _method(method):
    if method not in METHODS:
        raise ValueError("Unknown SEAL variant")
    return method


def _key(key):
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("Expected a 32-byte evaluation key")
    return key


def _matches(row):
    value = row["matches"]
    if type(value) is not int or not 0 <= value <= PATCHES:
        raise ValueError("Invalid SEAL patch count")
    return value


def classify(method, row, point=None):
    """A patch qualifies strictly below tau. The count threshold is inclusive."""
    _method(method)
    threshold = NATIVE if point is None else point["minimum_matches"]
    if type(threshold) is not int or not 1 <= threshold <= PATCHES:
        raise ValueError("Invalid SEAL count threshold")
    return "W" if _matches(row) >= threshold else "N"


def calibrate(method, rows):
    """Smallest integer threshold admitting at most five of 1,000 null images."""
    _method(method)
    counts = sorted((_matches(row) for row in rows), reverse=True)
    if len(counts) != 1000:
        raise ValueError("SEAL calibration requires the complete 1,000-image null panel")
    threshold = counts[5] + 1
    if threshold > PATCHES:
        raise ValueError("No feasible SEAL count threshold")
    return {"minimum_matches": threshold}


def _seed(material):
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def _public_patch(index, bits):
    # Upstream hashes a tuple of Python floats, using zero-based offsets.
    values = tuple(10000.0 * index + i + int(bit) for i, bit in enumerate(bits))
    return int.from_bytes(hashlib.sha256(str(values).encode()).digest()[-4:], "big")


class _Sampler:
    """Independent generator and bounded cache of per-issuer random projections."""

    def __init__(self, method, torch, device):
        self.public = _method(method) == "seal42"
        self.torch = torch
        self.device = torch.device(device)
        # The last cuda.manual_seed_all in the release adds four to its argument.
        self.offset = 4 if self.device.type == "cuda" else 0
        self.generator = torch.Generator(device=self.device)
        self.cache = OrderedDict()

    def _planes(self, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if len(self.cache) >= 12:
            self.cache.popitem(last=False)
        if self.public:
            self.generator.manual_seed(42 + self.offset)
        planes = self.torch.empty((PATCHES * BITS, DIM), device=self.device, dtype=self.torch.float32)
        for slot, plane in enumerate(planes.unbind()):
            if not self.public:
                i, j = divmod(slot, BITS)
                data = b"seal/projection\0" + struct.pack(">II", i + 1, j + 1) + key
                self.generator.manual_seed(_seed(data))
            plane.normal_(generator=self.generator)
        self.cache[key] = planes
        return planes

    def sample(self, embedding, key):
        torch = self.torch
        _key(key)
        key = b"" if self.public else key
        vector = torch.as_tensor(embedding, dtype=torch.float32, device=self.device)
        if vector.shape != (DIM,):
            raise ValueError("Unexpected SEAL semantic vector dimension")
        length = vector.norm()
        if not torch.isfinite(length) or not length > 0:
            raise ValueError("SEAL requires a nonzero, finite embedding")
        vector = vector / length
        planes = self._planes(key)
        if self.public:
            dots = torch.stack([torch.dot(r, vector) for r in planes.unbind()])
        else:
            dots = torch.sum(planes * vector, dim=1)
        bits = (dots > 0).to(torch.uint8).reshape(PATCHES, BITS).cpu().numpy()
        patches = torch.empty((PATCHES, 4, 2, 2), device=self.device, dtype=torch.float32)
        for i, patch in enumerate(patches.unbind()):
            if self.public:
                seed = _public_patch(i, bits[i]) + self.offset
            else:
                seed = _seed(b"seal/noise\0" + struct.pack(">I", i + 1) + bits[i].tobytes() + key)
            patch.normal_(generator=self.generator.manual_seed(seed))
        return patches.view(32, 32, 4, 2, 2).permute(2, 0, 3, 1, 4).reshape(4, 64, 64)


def _measure(reference, endpoint):
    """Match 1,024 disjoint spatial patches, each spanning four latent channels."""
    import torch

    observed = torch.as_tensor(endpoint, device=reference.device)
    if observed.shape != (4, 64, 64) or observed.shape != reference.shape:
        raise ValueError("Expected a single SEAL endpoint and reference, both 4×64×64")
    difference = observed.half() - reference.half()
    patches = difference.reshape(4, 32, 2, 32, 2).permute(1, 3, 0, 2, 4)
    distances = torch.linalg.vector_norm(patches.reshape(PATCHES, 16), dim=1).float()
    if not torch.isfinite(distances).all():
        raise ValueError("Non-finite SEAL patch distance")
    return {"matches": int((distances < TAU).sum().item())}


def _asset(name):
    value = os.environ.get(name)
    if not value or not Path(value).is_dir():
        raise ValueError(f"Set {name} to the pinned local model directory on the GPU server")
    return Path(value).resolve()


def _pooling(directory):
    """Check the two modules in the published fine-tuned sentence encoder."""
    modules = json.loads((directory / "modules.json").read_bytes())
    if [(m["type"], m["path"]) for m in modules] != [
        ("sentence_transformers.models.Transformer", ""),
        ("sentence_transformers.models.Pooling", "1_Pooling"),
    ]:
        raise ValueError("Unexpected SEAL sentence model")
    pool = json.loads((directory / "1_Pooling" / "config.json").read_bytes())
    modes = {k for k, v in pool.items() if k.startswith("pooling_mode_") and v}
    config = json.loads((directory / "sentence_bert_config.json").read_bytes())
    if (
        pool.get("word_embedding_dimension") != DIM
        or modes != {"pooling_mode_mean_tokens"}
        or config.get("max_seq_length") != 512
        or config.get("do_lower_case") is not False
    ):
        raise ValueError("Unexpected SEAL pooling or tokenizer configuration")


class Adapter:
    """Blind SEAL verification. The adapter never stores previews or per-image references."""

    def __init__(self, method: str, backend: Backend):
        self.method = _method(method)
        self.backend = backend
        torch = offline_gpu()
        from inspect import signature

        from transformers import (
            AutoModel,
            AutoTokenizer,
            Blip2ForConditionalGeneration,
            Blip2Processor,
            BlipImageProcessor,
        )

        blip = _asset("PILOTBIND_SEAL_BLIP2")
        encoder = _asset("PILOTBIND_SEAL_EMBED")
        _pooling(encoder)
        offline = {"local_files_only": True, "trust_remote_code": False}
        if "num_query_tokens" in signature(Blip2Processor.__init__).parameters:
            self.processor = Blip2Processor.from_pretrained(str(blip), local_files_only=True)
        else:
            # Older runtimes insert the 32 query embeddings in generate().
            # Preserve the checkpoint's exact vision transforms and tokenizer.
            self.processor = Blip2Processor(
                BlipImageProcessor.from_pretrained(str(blip), local_files_only=True),
                AutoTokenizer.from_pretrained(str(blip), **offline),
            )
        self.tokenizer = AutoTokenizer.from_pretrained(str(encoder), **offline)
        self.captioner = (
            Blip2ForConditionalGeneration.from_pretrained(
                str(blip), local_files_only=True, use_safetensors=True, torch_dtype=torch.float16
            )
            .eval()
            .to("cuda")
        )
        self.encoder = (
            AutoModel.from_pretrained(
                str(encoder), **offline, use_safetensors=True, torch_dtype=torch.float32
            )
            .eval()
            .to("cuda")
        )
        if (
            self.encoder.config.model_type != "mpnet"
            or self.captioner.config.text_config.model_type != "t5"
        ):
            raise ValueError("Unexpected SEAL caption or embedding model")
        self.sampler = _Sampler(self.method, torch, "cuda")

    def _reference(self, image, key):
        # One image per caption. The encoder has just MPNet and mask-aware mean pooling.
        torch = self.sampler.torch
        with torch.inference_mode():
            batch = self.processor(images=image.convert("RGB"), return_tensors="pt").to("cuda")
            output = self.captioner.generate(**batch)
            caption = self.processor.decode(output[0], skip_special_tokens=True)
            tokens = self.tokenizer(
                [caption.strip()], padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to("cuda")
            hidden = self.encoder(**tokens).last_hidden_state
            weights = tokens.attention_mask.unsqueeze(-1).to(hidden.dtype)
            embedding = ((hidden * weights).sum(dim=1) / weights.sum(dim=1))[0]
            return self.sampler.sample(embedding / embedding.norm(), key)

    def issue(self, prompts, key, seeds, indices):
        _key(key)
        if not prompts or len(prompts) != len(seeds) or len(indices) != len(prompts):
            raise ValueError("Invalid SEAL issuance batch")
        # The index is intentionally unused. This detector has no message field.
        z = np.stack([unmarked(seed) for seed in seeds])
        previews = self.backend.generate(prompts, z)
        latents = [self._reference(im, key).cpu().numpy() for im in previews]
        return self.backend.generate(prompts, np.stack(latents))

    def score(self, images, traces, keys):
        if not images or len(images) != len(traces) or len(images) != len(keys):
            raise ValueError("Invalid SEAL verification batch")
        return [
            _measure(self._reference(image, _key(key)), trace[50])
            for image, trace, key in zip(images, traces, keys, strict=True)
        ]
