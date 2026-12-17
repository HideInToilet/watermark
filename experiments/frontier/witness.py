"""Observed diffusion inputs for the paired GS++ experiment, without retaining latents."""

from __future__ import annotations

import numpy as np

from experiments.sd21.protocol import hash_bytes

from .controls import unmarked
from .sembind import _latent
from .suite import issuer_key, load, save_once

ISSUERS = ("gspp", "gspp_s", "tripwire_gspp", "pilotbind_gspp")


def snapshot(z):
    x = np.asarray(z, dtype="<f2")
    if x.shape != (4, 64, 64) or not np.isfinite(x).all():
        raise ValueError("Invalid latent at issuance")
    return {
        "latent": hash_bytes(x.tobytes()),
        "magnitude": hash_bytes(np.abs(x).tobytes()),
        "signs": hash_bytes(np.packbits(np.signbit(x)).tobytes()),
    }


def carrier(row):
    key = issuer_key("gspp", row)
    return snapshot(_latent("gspp", key, row["seed"], row["issue"]))


def verify(method, row, observed, base):
    expected = {"gspp": 1, "gspp_s": 3, "tripwire_gspp": 2, "pilotbind_gspp": 2}
    if method not in ISSUERS or len(observed) != expected[method]:
        raise ValueError("Unexpected GS++ issuance budget")
    if issuer_key(method, row) != issuer_key("gspp", row):
        raise ValueError("Different carrier key")
    if method == "gspp_s":
        if (
            observed[0] != base
            or observed[1] != snapshot(unmarked(row["seed"]))
            or observed[2]["magnitude"] != base["magnitude"]
        ):
            raise ValueError("SemBind requires an unsigned draft and the same GS++ amplitudes")
    elif observed[0] != base or observed[-1]["signs"] != base["signs"]:
        raise ValueError("Changed GS++ carrier or release signs")


class Capture:
    """Wrap issuance only. The verification method has no access to captured inputs."""

    def __init__(self, backend):
        self.backend = backend
        self.samples = []

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def generate(self, prompts, latents):
        self.samples.append(np.array(latents, copy=True))
        return self.backend.generate(prompts, latents)

    def record_unmasked(self, latents):
        self.samples.append(np.array(latents, copy=True))

    def finish(self, method, rows, path, *, cached):
        if cached:
            if self.samples:
                raise ValueError("Inconsistent cache for a GS++ issuer")
            saved = load(path)
        else:
            saved = [[snapshot(v) for v in values] for values in zip(*self.samples, strict=True)]
            self.samples.clear()
            if not path.exists():
                save_once(path, saved)
            if saved != load(path):
                raise ValueError("Issuance changed across invocations")
        for row, record in zip(rows, saved, strict=True):
            verify(method, row, record, carrier(row))
        return saved
