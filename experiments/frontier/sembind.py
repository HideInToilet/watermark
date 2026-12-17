"""Paper-based SemBind and carrier controls on the shared diffusion backend.

See sembind.md for the scope of each setting and the exact decision rules.
The verifier takes only RGB images, their blind inversions and issuer keys.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import math
import os
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import ncx2

from pilotbind.images import Backend, offline_gpu

from .controls import unmarked
from .sembind_signs import GS_LIMIT, PRC_LIMIT, N, derive, get_sign_layer

METHODS = ("gs_s", "gspp_s", "prc_s", "tr_s", "gs", "gspp", "prc", "tr", "prc512_s", "prc512")
SHAPE = (4, 64, 64)
DIMS = {"gs": N, "tr": N, "gspp": N // 2, "prc": N // 2, "prc512": N // 2}
MODEL_SHA = "ee22217258acd3c86899ce616cc5d7dbb6d14948208145a1daa7ace0c1943da3"
WEIGHT_SHA = "85f98477bc5c3ae37d429b527d852384fefe70a4c69b25b483759635f3e9ebfd"


def _check_digest(path, expected):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(data)
    if sha.hexdigest() != expected:
        raise ValueError("Unrecognized SemBind file: " + path.name)


def _network(torch):
    weights = Path(os.environ["PILOTBIND_SEMBIND"])
    source = Path(os.environ.get("PILOTBIND_SEMBIND_MODEL", weights.with_name("model.py")))
    _check_digest(source, MODEL_SHA)
    _check_digest(weights, WEIGHT_SHA)
    spec = importlib.util.spec_from_file_location("_semantics_official", source)
    if spec is None or spec.loader is None:
        raise ValueError("PILOTBIND_SEMBIND_MODEL must identify the official Python module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # PyTorch >= 2.1. Assign the loaded weights directly, without a second full copy.
    with torch.device("meta"):
        network = module.AttnSupConHashingModel(input_dim=1536, feat_dim=8192, hash_dim=1024)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    network.load_state_dict(state, strict=True, assign=True)
    return network.eval().to("cuda")


class Masker:
    """Released 1024-bit SemBind model. The DINO backbone belongs to the backend."""

    def __init__(self, backend: Backend):
        self.torch = offline_gpu()
        from transformers import AutoImageProcessor

        if backend.dino is None or backend.assets.dinov2 is None:
            raise ValueError("SemBind requires DINOv2-Giant on the shared GPU backend")
        self.dino = backend.dino
        # All queries with identical RGB content may share the same public feature.
        # The cache contains no key, label, index, prompt or inversion data.
        if not hasattr(backend, "_sembind_model"):
            processor = AutoImageProcessor.from_pretrained(
                str(backend.assets.dinov2),
                local_files_only=True,
                trust_remote_code=False,
                use_fast=False,
            )
            backend._sembind_model = processor, _network(self.torch), OrderedDict()
        self.processor, self.model, self._codes = backend._sembind_model

    def __call__(self, images):
        if not images:
            raise ValueError("Empty SemBind batch")
        rgb = [im.convert("RGB") for im in images]
        keys = tuple((im.size, hashlib.sha256(im.tobytes()).digest()) for im in rgb)
        if keys in self._codes:
            self._codes.move_to_end(keys)
            return self._codes[keys].copy()
        inputs = self.processor(images=rgb, return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            cls = self.dino(**inputs).last_hidden_state[:, 0, :]
            cls = self.torch.nn.functional.normalize(cls, dim=1)
            bits = self.model(cls, stage="binarize", s=12.0).cpu().numpy()
        if bits.shape != (len(images), 1024) or not np.isin(bits, [0, 1]).all():
            raise ValueError("Invalid semantic code")
        result = bits.astype(np.uint8)
        if len(self._codes) >= 1024:
            self._codes.popitem(last=False)
        self._codes[keys] = result.copy()
        return result


def _base(method):
    if method not in METHODS:
        raise ValueError("Unrecognized semantic binding method")
    return method.removesuffix("_s")


@lru_cache(maxsize=32)
def _permutation(key):
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("Expected a 32-byte benchmark key")
    # SemBind specifies a secret fixed permutation. Sort keyed tags reproducibly.
    tags = [
        hmac.digest(key, b"sembind/permutation/" + i.to_bytes(4, "big"), "sha256") for i in range(N)
    ]
    return np.array(sorted(range(N), key=tags.__getitem__), dtype=np.int64)


def mask_signs(method, key, bits):
    if not method.endswith("_s"):
        raise ValueError("Expected a SemBind variant")
    active = DIMS[_base(method)]
    bits = np.asarray(bits)
    if bits.shape != (1024,) or not np.isin(bits, (0, 1)).all():
        raise ValueError("Expected a 1024-bit vector")
    signs = np.tile(1.0 - 2.0 * bits, N // 1024)
    signs[active:] = 1.0
    return signs[_permutation(key)].reshape(SHAPE)


@lru_cache(maxsize=32)
def _gs(key):
    """Fixed issuer pattern and XOR key of Gaussian_Shading, one-bit detection."""
    raw = hashlib.shake_256(derive(key, b"gs/bits")).digest((256 + N) // 8)
    bits = np.unpackbits(np.frombuffer(raw, np.uint8))
    return bits[:256].reshape(4, 8, 8), bits[256:].reshape(SHAPE)


def _gs_matches(z, key):
    owner, pad = _gs(key)
    votes = ((z > 0) ^ pad).reshape(4, 8, 8, 8, 8).sum(axis=(1, 3))
    return int(np.count_nonzero((votes > 32) == owner))


# The official Tree-Ring circle reverses the y coordinate before centering.
_Y, _X = np.ogrid[:64, :64]
_RADIUS = np.maximum(1, np.ceil(np.hypot(_Y - 31, _X - 32))).astype(np.int32)
_RING = _RADIUS <= 10


@lru_cache(maxsize=32)
def _target(key):
    rng = np.random.default_rng(int.from_bytes(derive(key, b"tree/rings"), "big"))
    reference = np.fft.fftshift(np.fft.fft2(rng.standard_normal(SHAPE)[3]))
    return reference[0, _RADIUS[_RING]]


def _tree_issue(z, key):
    out = z.copy()
    spectrum = np.fft.fftshift(np.fft.fft2(z[3]))
    spectrum[_RING] = _target(key)
    out[3] = np.fft.ifft2(np.fft.ifftshift(spectrum)).real
    return out


def _tree_score(z, key):
    observed = np.fft.fftshift(np.fft.fft2(z[3]))[_RING]
    target = _target(key)
    std = np.std(np.concatenate((observed.real, observed.imag)), ddof=1)
    if not std:
        raise ValueError("Degenerate Tree-Ring sample")
    distance = float(np.sum(np.abs(observed - target) ** 2) / std**2)
    noncentral = float(np.sum(np.abs(target) ** 2) / std**2)
    p = float(ncx2.cdf(distance, df=2 * observed.size, nc=noncentral))
    if not math.isfinite(p):
        raise ValueError("Non-finite Tree-Ring probability")
    return {"p_value": p, "l1": float(np.abs(observed - target).mean()), "index_hat": None}


def _latent(base, key, seed, index):
    rng = np.random.default_rng(
        int.from_bytes(derive(key, b"sample/" + int(seed).to_bytes(8, "big")), "big")
    )
    if base == "tr":
        return _tree_issue(rng.standard_normal(SHAPE), key)
    if base == "gs":
        owner, pad = _gs(key)
        # In the original GS implementation the upper half-normal carries one.
        signs = 2.0 * (np.tile(owner, (1, 8, 8)) ^ pad) - 1.0
    else:
        signs = get_sign_layer(base, key).encode_signs(index, rng)[0].reshape(SHAPE)
    if base in ("gspp", "prc"):
        # Tripwire-WM Appendix A: the geometric detectors must be able to
        # reconstruct the magnitudes from the recovered index and key alone.
        from .tripwire import Field

        return signs * Field.from_key(key, index).reference.reshape(SHAPE)
    return signs * np.abs(rng.standard_normal(SHAPE))


def _measure(base, key, z):
    if base == "tr":
        return _tree_score(z, key)
    if base == "gs":
        return {"matches": _gs_matches(z, key), "index_hat": None}
    result = get_sign_layer(base, key).decode_blind(z.ravel())
    if base == "gspp":
        # The index is a candidate until the owner passes the chosen threshold.
        return {"matches": result["gs_matches"], "index_hat": result["candidate"]}
    return {name: result[name] for name in ("decoded", "detect", "detect_z", "index_hat")}


class Adapter:
    def __init__(self, method: str, backend: Backend):
        self.method = method
        self.base = _base(method)
        self.backend = backend
        self.masker = Masker(backend) if method.endswith("_s") else None

    def issue(self, prompts, key, seeds, indices):
        if not prompts or len(prompts) != len(seeds) or len(prompts) != len(indices):
            raise ValueError("Invalid issuance batch")
        if self.base in ("prc", "gspp") and len(set(indices)) != len(indices):
            raise ValueError("Repeated index in issuance batch")
        batch = np.stack(
            [_latent(self.base, key, seed, i) for seed, i in zip(seeds, indices, strict=True)]
        )
        if self.method == "gspp_s" and hasattr(self.backend, "record_unmasked"):
            self.backend.record_unmasked(batch)
        if self.masker is not None:
            aux = np.stack([unmarked(s) for s in seeds])
            codes = self.masker(self.backend.generate(prompts, aux))
            for x, bits in zip(batch, codes, strict=True):
                x *= mask_signs(self.method, key, bits)
        return self.backend.generate(prompts, batch)

    def score(self, images, traces, keys):
        if not images or len(images) != len(traces) or len(images) != len(keys):
            raise ValueError("Invalid verification batch")
        codes = self.masker(images) if self.masker is not None else None
        rows = []
        for i, (trace, key) in enumerate(zip(traces, keys, strict=True)):
            z = np.asarray(trace[50], dtype=np.float64)
            if z.shape != SHAPE or not np.isfinite(z).all():
                raise ValueError("Invalid inversion endpoint")
            if codes is not None:
                z = z * mask_signs(self.method, key, codes[i])
            rows.append(_measure(self.base, key, z))
        return rows


def native(method):
    """Published single-issuer rules. GS has a one-bit convention in its public code."""
    base = _base(method)
    if base == "tr":
        return {"p_below": 1e-6}
    if base == "prc":
        return {"test_bits": 20}
    if base == "prc512":
        return {"test_bits": 20, "minimum_z": PRC_LIMIT}
    return {"minimum_matches": GS_LIMIT if base == "gspp" else GS_LIMIT - 1}


def _number(value, low, high):
    if type(value) not in (float, int) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError("Invalid test statistic or cutoff")
    return value


def _matches(row):
    value = row["matches"]
    if type(value) is not int or not 0 <= value <= 256:
        raise ValueError("Expected an integer number of matching bits in [0, 256]")
    return value


def classify(method, row, point=None):
    base = _base(method)
    p = native(method) if point is None else point
    if base == "tr":
        yes = _number(row["p_value"], 0, 1) < _number(p["p_below"], 0, 1)
    elif base in ("prc", "prc512"):
        if p["test_bits"] != 20 or type(row["decoded"]) is not bool:
            raise ValueError("Expected the frozen 20-bit PRC test")
        yes = row["decoded"]
        if base == "prc512":
            limit = _number(p["minimum_z"], 0, math.inf)
            yes = _number(row["detect_z"], -math.inf, math.inf) >= limit or yes
    else:
        limit = p["minimum_matches"]
        if type(limit) is not int or not 1 <= limit <= 256:
            raise ValueError("Invalid bit-match threshold")
        yes = _matches(row) >= limit and (base == "gs" or row["index_hat"] is not None)
    return "W" if yes else "N"


def calibrate(method, rows):
    """Keep ties intact. The sixth false acceptance is the first unacceptable one."""
    base = _base(method)
    if len(rows) != 1000:
        raise ValueError("Calibration requires the 1000 preregistered unmarked queries")
    for row in rows:
        classify(method, row)
    if base == "tr":
        limit = sorted(r["p_value"] for r in rows)[5]
        if limit == 0:
            raise ValueError("No positive Tree-Ring threshold satisfies the cap")
        return {"p_below": limit}
    if base == "prc":
        # Changing the number of test bits would change the issued codebook.
        return native(method)
    if base == "prc512":
        fixed = sum(r["decoded"] for r in rows)
        if fixed > 5:
            raise ValueError("Fixed PRC decoder alone exceeds the calibration cap")
        other = sorted((r["detect_z"] for r in rows if not r["decoded"]), reverse=True)
        return {"test_bits": 20, "minimum_z": max(0.0, math.nextafter(other[5 - fixed], math.inf))}
    scores = sorted((_matches(r) for r in rows), reverse=True)
    if scores[5] == 256:
        raise ValueError("No feasible bit-match threshold")
    return {"minimum_matches": scores[5] + 1}
