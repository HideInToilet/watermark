"""Load the calibrated response from an explicitly supplied server-side asset."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .response import LinearResponse


@dataclass(frozen=True)
class Calibration:
    fit_digest: str
    sha256: str

    def __post_init__(self):
        for token in (self.fit_digest, self.sha256):
            if (
                not isinstance(token, str)
                or len(token) != 64
                or any(c not in "0123456789abcdef" for c in token)
            ):
                raise ValueError("Invalid calibration digest")

    def resolve(self):
        path = os.environ.get("PILOTBIND_LITE_RESPONSE")
        if not path:
            raise ValueError(
                "Set PILOTBIND_LITE_RESPONSE to the calibrated response file on the GPU host"
            )
        file = Path(path)
        st = file.stat()
        return _read(self, file.resolve(), st.st_mtime_ns, st.st_size)


@lru_cache(maxsize=4)
def _read(spec, file, mtime, size):
    if size > 65536 or not file.is_file():
        raise ValueError("Unexpected calibration file")
    data = json.loads(file.read_bytes())
    model = data.get("model") if isinstance(data, dict) else None
    if (
        not isinstance(model, dict)
        or set(model) != {"weights", "intercept", "fit_digest"}
        or model["fit_digest"] != spec.fit_digest
    ):
        raise ValueError("Unexpected response calibration")
    raw = json.dumps(
        model, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    if hashlib.sha256(raw).hexdigest() != spec.sha256:
        raise ValueError("Response does not match its registered digest")
    return LinearResponse(tuple(model["weights"]), model["intercept"], model["fit_digest"])
