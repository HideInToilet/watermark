"""Low-rate tail-biting code for nonrepeating issue numbers."""

from __future__ import annotations

import hmac

import numpy as np

from .trellis import SignTrellis


class CompactTrellis(SignTrellis):
    """64 bits per frame. A key must never issue the same number twice."""

    bits = 64
    width = 256

    def __init__(self, master):
        if not isinstance(master, bytes) or len(master) != 32:
            raise ValueError("Expected 32 bytes of issuer key material")
        super().__init__(hmac.digest(master, b"pilotbind/unique-index/v1", "sha256"))

    def _frame(self, index):
        data = index.to_bytes(4, "big")
        tag = hmac.digest(self._check, data, "sha256")[:4]
        return tag + self._conceal(tag, data)

    def encode_signs(self, index_i, rng=None):
        if type(index_i) is not int or not 0 <= index_i < 2**32:
            raise ValueError("Index outside unsigned 32-bit range")
        bits = np.unpackbits(np.frombuffer(self._frame(index_i), dtype=np.uint8))
        signs = self._signs(bits)
        return signs, signs.copy(), bits

    def decode_blind(self, endpoint):
        failed = {"detected": False, "index_hat": None, "sigma_hat": None}
        z = np.asarray(endpoint, dtype=np.float64).reshape(-1)
        if z.size != self.bits * self.width or not np.isfinite(z).all() or not np.any(z):
            return failed
        bits = self._viterbi(z)
        frame = np.packbits(bits).tobytes()
        index = int.from_bytes(self._conceal(frame[:4], frame[4:]), "big")
        if not hmac.compare_digest(frame, self._frame(index)):
            return failed
        return {"detected": True, "index_hat": index, "sigma_hat": self._signs(bits)}
