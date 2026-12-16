"""Blind extraction from the query path and the verification key."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from .carrier import BlindGSPP, latent_to_dct
from .channel import Band, Reading, Sketch
from .descriptors import drift
from .trajectory import PathStats, STEPS, measure


@dataclass(frozen=True)
class Observation:
    status: str
    index: Optional[int] = None
    reading: Optional[Reading] = None
    path: Optional[PathStats] = None
    pc: Optional[dict] = None

    def record(self) -> dict:
        return asdict(self)

    @classmethod
    def parse(cls, item: dict) -> "Observation":
        values = dict(item)
        if item.get("reading") is not None:
            obj = item["reading"]
            bands = {k: Band(**v) for k, v in obj["bands"].items()}
            values["reading"] = Reading(**{**obj, "bands": bands, "cells": tuple(obj["cells"])})
        if item.get("path") is not None:
            path = item["path"]
            values["path"] = PathStats(tuple(path["transfer"]), tuple(path["residual"]), path["late"])
        return cls(**values)


class Reader:
    """The only index used by this reader is decoded from the current endpoint."""

    def __init__(self, key: BlindGSPP, *, instance_only: bool = False, cache: bool = False):
        self.key = key
        self.instance_only = instance_only
        self._cache = cache
        self._last = None

    def read(self, trace: dict[int, np.ndarray], descriptors: dict,
             purified_sscd: np.ndarray) -> Observation:
        if set(trace) != set(STEPS) or any(
            np.shape(x) != (4, 64, 64) or not np.isfinite(x).all() for x in trace.values()
        ):
            return Observation("invalid_trace")
        endpoint = latent_to_dct(trace[50])
        decoded = self.key.decode_blind(endpoint)
        if not decoded["detected"]:
            return Observation("no_sign")
        index = int(decoded["index_hat"])
        if self._last is None or self._last.index != index:
            self._last = Sketch(self.key.k_prng, index, cache=self._cache)
        sketch = self._last
        signs = decoded["sigma_hat"]
        try:
            bundle = {"sscd": descriptors["sscd"]} if self.instance_only else descriptors
            reading = sketch.observe(endpoint, signs, bundle, instance_only=self.instance_only)
            pc = drift(bundle["sscd"], purified_sscd)
            path = measure(trace, sketch.reference(signs))
            path.direction()
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return Observation("degenerate", index)
        if not reading.scores:
            return Observation("low_information", index, reading, path, pc)
        return Observation("decoded", index, reading, path, pc)
