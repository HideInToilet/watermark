"""Unit-vector SSCD, DINOv2 and spatial luminance descriptors."""

from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np


def unit(x: np.ndarray, *, center: bool = False) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2) or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite vector or matrix of vectors")
    if center:
        x = x - x.mean(axis=-1, keepdims=True)
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if (length <= 1e-12).any() or not np.isfinite(length).all():
        raise ValueError("Degenerate descriptor")
    return x / length


@lru_cache(maxsize=4)
def orthogonal(dimension: int, width: int, tag: str) -> np.ndarray:
    """Deterministic public feature compression with a fixed QR sign convention."""
    if not 0 < width <= dimension:
        raise ValueError("Expected 0 < width <= dimension")
    label = f"pilotbind|ortho_reducer|v1|{tag}|{dimension}|{width}"
    seed = int.from_bytes(hashlib.sha256(label.encode()).digest()[:16], "big")
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dimension, width)), mode="reduced")
    reduction = np.ascontiguousarray(q * np.where(np.diag(r) < 0.0, -1.0, 1.0))
    reduction.flags.writeable = False
    return reduction


def luminance(rgb: np.ndarray) -> np.ndarray:
    """16 by 16 mean-centered luminance. Input units depend on dtype, never on the maximum."""
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[-1] != 3 or not image.size:
        raise ValueError("Expected an H x W x 3 RGB image")
    if image.dtype == np.uint8:
        image = image.astype(np.float64) / 255
    elif image.dtype.kind == "f" and np.isfinite(image).all() and image.min() >= 0 and image.max() <= 1:
        image = image.astype(np.float64)
    else:
        raise ValueError("Input must be uint8 or normalized floating point RGB")
    h, w, _ = image.shape
    if h % 16 or w % 16:
        raise ValueError("Resize spatial dimensions to multiples of 16 before binding")
    y = image @ np.array([0.299, 0.587, 0.114])
    boxes = y.reshape(16, h // 16, 16, w // 16).mean(axis=(1, 3))
    return unit(boxes.reshape(-1), center=True)


def visual_bundle(sscd: np.ndarray, cls: np.ndarray, patches: np.ndarray, rgb: np.ndarray) -> dict:
    """DINOv2 giant at 224 pixels, without CLS or register tokens in patches."""
    sscd, cls, patches = (np.asarray(v, np.float64) for v in (sscd, cls, patches))
    if sscd.shape != (512,) or cls.shape != (1536,) or patches.shape != (256, 1536):
        raise ValueError("Expected SSCD-512, DINOv2-giant CLS and 16 by 16 patch tokens")
    cells = patches.reshape(4, 4, 4, 4, 1536).mean(axis=(1, 3)).reshape(16, 1536)
    return {
        "sscd": unit(sscd),
        "dinov2": unit(cls @ orthogonal(1536, 256, "dino_cls_256"), center=True),
        "local_grid": unit(cells @ orthogonal(1536, 128, "dino_cell_128"), center=True),
        "phys_lf": luminance(rgb),
    }


def drift(raw: np.ndarray, purified: np.ndarray) -> dict:
    """Instance cosine drift and sign changes in a fixed public orthogonal basis."""
    x, y = unit(raw), unit(purified)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("PC requires two matching vectors")
    q = orthogonal(x.size, min(128, x.size), "pc_sscd")
    return {
        "cos": float(1.0 - np.clip(x @ y, -1.0, 1.0)),
        "bits": int(np.count_nonzero((x @ q >= 0) != (y @ q >= 0))),
    }
