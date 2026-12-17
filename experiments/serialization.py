"""Strict receipts and discrete fields, with bounded numerical error for recomputed statistics."""

from __future__ import annotations

import csv
import json
import math
from io import StringIO

ABS_TOL = 1e-12


def _near(x, y):
    return math.isfinite(x) and math.isfinite(y) and abs(x - y) <= ABS_TOL


def _same_json(x, y):
    if type(x) is not type(y):
        return False
    if isinstance(x, float):
        return _near(x, y)
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(_same_json(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(_same_json(a, b) for a, b in zip(x, y, strict=True))
    return x == y


def _same_csv(a, b):
    x = list(csv.reader(StringIO(a.decode("utf8"))))
    y = list(csv.reader(StringIO(b.decode("utf8"))))
    if not x or len(x) != len(y) or x[0] != y[0]:
        return False
    fields = x[0]
    for left, right in zip(x[1:], y[1:], strict=True):
        if len(left) != len(fields) or len(right) != len(fields):
            return False
        for k, u, v in zip(fields, left, right, strict=True):
            if u == v:
                continue
            if k in {"distance", "information", "label_pooled"} or k.startswith(("se_", "se0_")):
                try:
                    if _near(float(u), float(v)):
                        continue
                except ValueError:
                    return False
            return False
    return True


def comparison(name, stored, rebuilt):
    """Preserve full-precision outputs while tolerating BLAS and libm last-bit differences."""
    stored = stored.replace(b"\r\n", b"\n")
    if stored == rebuilt:
        return "exact"
    if name == "queries.csv" and _same_csv(stored, rebuilt):
        return "numeric"
    if name in ("summary.json", "controls.json", "policy.json") and _same_json(
        json.loads(stored), json.loads(rebuilt)
    ):
        return "numeric"
    raise ValueError(f"Changed analysis output: {name}")
