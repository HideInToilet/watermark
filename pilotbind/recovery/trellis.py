"""A tail-biting trellis on the signs, leaving magnitudes for the blind content sketch.

The owner check is applied to one recovered frame. It never looks up an image or
enumerates issued indices. The code is for error correction. It does not inherit
a pseudorandom-code indistinguishability theorem.
"""

from __future__ import annotations

import hashlib
import hmac
import os

import numpy as np


class SignTrellis:
    """A 32-bit issue number, 48-bit nonce and 48-bit keyed consistency tag."""

    bits = 128
    width = 128
    memory = 10
    states = 1 << memory

    def __init__(self, master: bytes):
        if not isinstance(master, bytes) or len(master) != 32:
            raise ValueError("Expected 32 bytes of issuer key material")

        def derive(domain):
            return hmac.digest(master, b"pilotbind/trellis/v1/" + domain, "sha256")

        self.k_prng = derive(b"sketch")
        self._mask = derive(b"mask")
        self._check = derive(b"check")
        self._seed = derive(b"branches")
        # A single keyed interleaver distributes each branch over all frequency bands.
        rng = np.random.default_rng(int.from_bytes(derive(b"interleave"), "big"))
        self._permutation = rng.permutation(self.bits * self.width)
        self._book = None

    @property
    def book(self):
        if self._book is None:
            shape = (self.bits, self.states * 2, self.width)
            data = hashlib.shake_256(self._seed).digest(int(np.prod(shape)) // 8)
            code = np.unpackbits(np.frombuffer(data, dtype=np.uint8)).reshape(shape)
            self._book = code.view(np.int8)
            self._book *= -2
            self._book += 1
            self._book.flags.writeable = False
        return self._book

    def _conceal(self, nonce: bytes, value: bytes):
        pad = hmac.digest(self._mask, nonce, "sha256")
        return bytes(a ^ b for a, b in zip(value, pad[:4], strict=True))

    def _words(self, bits):
        # Word t contains the current bit and the previous memory bits modulo frame length.
        words = np.zeros(self.bits, dtype=np.int32)
        for delay in range(self.memory + 1):
            words |= np.roll(bits.astype(np.int32), delay) << delay
        return words

    def _signs(self, bits):
        signs = np.empty(self.width * self.bits, dtype=np.float64)
        signs[self._permutation] = self.book[np.arange(self.bits), self._words(bits)].ravel()
        return signs

    def encode_signs(self, index_i, rng=None):
        if type(index_i) is not int or not 0 <= index_i < 2**32:
            raise ValueError("Index outside unsigned 32-bit range")
        nonce = os.urandom(6) if rng is None else rng.bytes(6)
        data = nonce + self._conceal(nonce, index_i.to_bytes(4, "big"))
        frame = data + hmac.digest(self._check, data, "sha256")[:6]
        bits = np.unpackbits(np.frombuffer(frame, dtype=np.uint8))
        signs = self._signs(bits)
        return signs, signs.copy(), bits

    def _viterbi(self, observations):
        # For a Gaussian-amplitude channel, the linear metric is the small-SNR
        # limit of the sign log likelihood ratio. Bound extreme DCT coefficients.
        y = observations[self._permutation].reshape(self.bits, self.width)
        y = np.clip(y, -3.0, 3.0).astype(np.float32)
        utilities = np.einsum("tbi,ti->tb", self.book, y, optimize=False)
        dest = np.arange(self.states)
        parent_0 = dest >> 1
        parent_1 = parent_0 + self.states // 2
        costs = np.zeros(self.states, dtype=np.float32)
        takes = np.empty((2, self.bits, self.states), dtype=bool)
        for turn in range(2):
            for i in range(self.bits):
                a = costs[parent_0] + utilities[i, : self.states]
                b = costs[parent_1] + utilities[i, self.states :]
                takes[turn, i] = b > a
                costs = np.maximum(a, b)
        state = int(np.argmax(costs))
        decoded = np.empty(self.bits, dtype=np.uint8)
        # Trace back a full central frame to allow both ends to see context.
        for t in range(2 * self.bits - 1, self.bits // 2 - 1, -1):
            turn, slot = divmod(t, self.bits)
            if t < self.bits + self.bits // 2:
                decoded[slot] = state & 1
            state = (state >> 1) + int(takes[turn, slot, state]) * (self.states // 2)
        return decoded

    def decode_blind(self, endpoint):
        failed = {"detected": False, "index_hat": None, "sigma_hat": None}
        z = np.asarray(endpoint, dtype=np.float64).reshape(-1)
        if z.size != self.bits * self.width or not np.isfinite(z).all() or not np.any(z):
            return failed
        bits = self._viterbi(z)
        frame = np.packbits(bits).tobytes()
        tag = hmac.digest(self._check, frame[:10], "sha256")[:6]
        if not hmac.compare_digest(frame[10:], tag):
            return failed
        index = int.from_bytes(self._conceal(frame[:6], frame[6:10]), "big")
        return {"detected": True, "index_hat": index, "sigma_hat": self._signs(bits)}
