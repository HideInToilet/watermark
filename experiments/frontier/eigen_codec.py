"""Zero-bit PRC and real Fourier coordinates from EigenMark (arXiv:2612.19030)."""

from __future__ import annotations

import hashlib
import hmac
import math
from functools import lru_cache

import numpy as np
from scipy.special import erf

from .controls import unmarked
from .sembind_signs import _system

SIZE = 4 * 64 * 64


@lru_cache(maxsize=1)
def coordinates():
    # Choose the lexicographically first member of each conjugate pair.
    frequencies = []
    for row in range(64):
        for col in range(64):
            mate = (-row % 64, -col % 64)
            if (row, col) > mate:
                continue
            radius = min(row, 64 - row) ** 2 + min(col, 64 - col) ** 2
            frequencies.append((radius, row, col, *mate))
    p, q, order = [], [], []
    for _, row, col, r, c in sorted(frequencies):
        for chan in range(4):
            i = chan * 4096 + row * 64 + col
            j = chan * 4096 + r * 64 + c
            order.append(i)
            if i == j:
                p.append(i)
            else:
                q.append((i, j))
                order.append(j)
    first, second = np.array(q).T
    # Positions in frequency order corresponding to real and imaginary components.
    direct = np.asarray(order, dtype=np.int32)
    back = np.argsort(direct)
    return (np.array(p), first, second, back[p], back[first], back[second])


def fourier(z):
    x = np.asarray(z, dtype=np.float64)
    if x.shape[-3:] != (4, 64, 64) or not np.isfinite(x).all():
        raise ValueError("Expected finite SD 2.1 latents")
    f = np.fft.fft2(x, norm="ortho").reshape(*x.shape[:-3], SIZE)
    dc, a, _, idc, ia, ib = coordinates()
    y = np.empty(f.shape, dtype=np.float64)
    y[..., idc] = f[..., dc].real
    y[..., ia] = np.sqrt(2) * f[..., a].real
    y[..., ib] = np.sqrt(2) * f[..., a].imag
    return y


def spatial(y):
    if np.shape(y)[-1] != SIZE or not np.isfinite(y).all():
        raise ValueError("Expected a full real frequency vector")
    dc, a, b, idc, ia, ib = coordinates()
    f = np.empty(y.shape, dtype=np.complex128)
    f[..., dc] = y[..., idc]
    f[..., a] = (y[..., ia] + 1j * y[..., ib]) / np.sqrt(2)
    f[..., b] = f[..., a].conj()
    return np.fft.ifft2(f.reshape(*y.shape[:-1], 4, 64, 64), norm="ortho").real


def parameters(length):
    if not 44 <= length <= SIZE:
        raise ValueError("Invalid zero-bit subspace dimension")
    secpar = math.comb(length, 3).bit_length() - 1
    checks = length - 2 * secpar - 17
    if checks <= 0:
        raise ValueError("No parity supports")
    return secpar, checks, 1 - 2 ** (-1 / secpar)


class ZeroBit:
    def __init__(self, master, length):
        if not isinstance(master, bytes) or len(master) != 32:
            raise ValueError("Use 32 bytes of key material")
        self.n = length
        self.master = master
        self.random, checks, self.eta = parameters(length)
        rng = np.random.default_rng(
            int.from_bytes(hmac.digest(master, b"zero-bit-key", "sha256"), "big")
        )
        self.generator, parity = _system(self.n, self.random + 17, self.random, rng)
        self.support = parity.indices.reshape(checks, 3)
        self.test = rng.integers(0, 2, 17, dtype=np.uint8)
        self.mask = rng.integers(0, 2, self.n, dtype=np.uint8)

    def encode(self, seed):
        tag = b"zero-bit-signs/" + int(seed).to_bytes(8, "big")
        rng = np.random.default_rng(
            int.from_bytes(hmac.digest(self.master, tag, hashlib.sha256), "big")
        )
        bits = np.concatenate((self.test, rng.integers(0, 2, self.random, dtype=np.uint8)))
        word = ((self.generator @ bits) & 1) ^ self.mask
        return 1.0 - 2.0 * (word ^ (rng.random(self.n) < self.eta))

    def measure(self, x, variance):
        if (
            x.shape != (self.n,)
            or variance.shape != (self.n,)
            or np.any(variance <= 0)
            or not np.isfinite(x).all()
            or not np.isfinite(variance).all()
        ):
            raise ValueError("Invalid zero-bit input")
        h = erf(x / np.sqrt(2 * variance * (1 + variance)))
        soft = (1 - 2 * self.eta) * (1.0 - 2.0 * self.mask) * h
        v = np.arctanh(np.prod(soft[self.support], axis=1))
        norm = np.linalg.norm(v)
        return float(v.sum() / (np.sqrt(2) * norm)) if norm else 0.0


@lru_cache(maxsize=16)
def carrier(key, length):
    return ZeroBit(key, length)


def full_latent(key, seed):
    signs = carrier(key, SIZE).encode(seed).reshape(4, 64, 64)
    return (signs * np.abs(unmarked(seed))).astype(np.float32)
