"""Blind G-Cos and L-SPD detectors on the shared PRC and GS++ endpoints.

Lee et al. (ICML 2026), Definitions 4.5 and 4.8, with the blind reference
and the sign gate from Tripwire-WM, Section 5.1 and Appendix A. The two
detectors share observations but have independent thresholds and decisions.
"""

from __future__ import annotations

import math

import numpy as np

from . import sembind
from .sembind_signs import get_sign_layer
from .tripwire import Field

CARRIERS = {
    "gcos_gspp": "gspp",
    "lspd_gspp": "gspp",
    "gcos_prc": "prc",
    "lspd_prc": "prc",
}
METHODS = tuple(CARRIERS)
GRID = 16
TOP = 5
EPSILON = 1e-6


def _carrier(method):
    if method not in CARRIERS:
        raise ValueError("Unknown geometric detector")
    return CARRIERS[method]


def _endpoint(data):
    z = np.asarray(data, dtype=np.float64)
    if z.shape != (4, 64, 64) or not np.isfinite(z).all():
        raise ValueError("Expected a finite SD 2.1 latent")
    return z


def gcos(first, second):
    a = _endpoint(first).ravel()
    b = _endpoint(second).ravel()
    scale = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not math.isfinite(scale) or scale == 0:
        raise ValueError("Undefined global cosine")
    return float(np.clip((a @ b) / scale, -1.0, 1.0))


def _covariances(z):
    side = 64 // GRID
    # Each spatial position contributes one token of four channel values.
    patches = _endpoint(z).reshape(4, GRID, side, GRID, side)
    tokens = patches.transpose(1, 3, 2, 4, 0).reshape(GRID**2, side**2, 4)
    centered = tokens - tokens.mean(axis=1, keepdims=True)
    return centered.transpose(0, 2, 1) @ centered / side**2 + EPSILON * np.eye(4)


def lspd(first, second):
    p, q = _covariances(first), _covariances(second)
    # Cholesky whitening has the same generalized eigenvalues as P^-1/2 Q P^-1/2.
    inv = np.linalg.inv(np.linalg.cholesky(p))
    relative = inv @ q @ inv.transpose(0, 2, 1)
    eigenvalues = np.linalg.eigvalsh((relative + relative.transpose(0, 2, 1)) * 0.5)
    if not np.isfinite(eigenvalues).all() or np.any(eigenvalues <= 0):
        raise ValueError("Invalid local covariance spectrum")
    distances = np.linalg.norm(np.log(eigenvalues), axis=1)
    return float(np.partition(distances, -TOP)[-TOP:].mean())


def _read(carrier, endpoint, key):
    z = _endpoint(endpoint)
    evidence = get_sign_layer(carrier, key).decode_blind(z.ravel())
    index = evidence["index_hat"]
    row = {"carrier": carrier, "index_hat": index, "gcos": None, "lspd": None}
    if carrier == "gspp":
        row["gs_matches"] = evidence["gs_matches"]
    if evidence["detected"]:
        magnitude = Field.from_key(key, index).reference
        reference = (evidence["sigma_hat"] * magnitude).reshape(z.shape)
        row.update(gcos=gcos(reference, z), lspd=lspd(reference, z))
    return row


class Adapter:
    """Re-use the raw carrier's issuance, image variants, keys and inversion traces."""

    def __init__(self, method, backend):
        self.base = _carrier(method)
        self.carrier = sembind.Adapter(self.base, backend)

    def issue(self, prompts, key, seeds, indices):
        return self.carrier.issue(prompts, key, seeds, indices)

    def score(self, images, traces, keys):
        if not images or len(images) != len(traces) or len(images) != len(keys):
            raise ValueError("Invalid geometric verification batch")
        return [_read(self.base, t[50], key) for t, key in zip(traces, keys, strict=True)]


def _number(metric, value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("Expected a finite geometric statistic")
    if (metric == "gcos" and not -1 <= value <= 1) or (metric == "lspd" and value < 0):
        raise ValueError("Geometric statistic outside its domain")
    return value


def _value(method, row):
    carrier = _carrier(method)
    if row["carrier"] != carrier:
        raise ValueError("The sign carrier and requested detector disagree")
    index = row["index_hat"]
    if carrier == "gspp":
        matches = row["gs_matches"]
        if type(matches) is not int or not 0 <= matches <= 256:
            raise ValueError("Invalid GS++ match count")
        if (matches >= sembind.GS_LIMIT) != (index is not None):
            raise ValueError("Inconsistent GS++ sign gate")
    if index is None:
        if row["gcos"] is not None or row["lspd"] is not None:
            raise ValueError("A geometric score requires a recovered index")
        return None
    if type(index) is not int or not 0 <= index < 2**32:
        raise ValueError("Unexpected sign-layer index")
    metric = method.split("_")[0]
    return _number(metric, row[metric])


def classify(method, row, point=None):
    """Both reporting modes require the point computed on the independent clean set."""
    _carrier(method)
    if point is None or point["method"] != method:
        raise ValueError("Provide the detector's clean calibration point")
    metric = method.split("_")[0]
    threshold = _number(metric, point["threshold"])
    value = _value(method, row)
    if value is None:
        return "N"
    passed = value >= threshold if metric == "gcos" else value <= threshold
    return "W" if passed else "F"


def calibrate(method, rows, genuine_rows):
    """Fit on the 80 clean images only. Audit the resulting gate on all 1,000 nulls."""
    _carrier(method)
    if len(rows) != 1000:
        raise ValueError("Geometric verification requires the 1,000-image null panel")
    clean = [r for r in genuine_rows if r["_task"] == "clean"]
    if len(clean) != 80:
        raise ValueError("Expected 80 clean calibration observations")
    values = [_value(method, row) for row in clean]
    available = [v for v in values if v is not None]
    if not available:
        raise ValueError("No sign-layer reading on the clean calibration panel")
    # Target 99.5% acceptance conditional on sign detection. With <200
    # observations the empirical quantile allows no geometric rejection.
    available.sort(reverse=method.startswith("lspd_"))
    point = {
        "method": method,
        "threshold": available[len(available) // 200],
        "clean": len(clean),
        "decoded": len(available),
    }
    if sum(classify(method, row, point) == "W" for row in rows) > 5:
        raise ValueError("The fixed geometric operating point exceeds the null cap")
    return point
