"""Hilbert Watermarking. Guo et al., arXiv:2612.09392, Algorithms 1–3."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

from . import sembind
from .controls import unmarked
from .sembind_signs import derive

SIZE, CHANNELS = 64, 4
BITS, COPIES, MARGIN = 256, 5, 0.3
NATIVE = 148
METHOD = "hilbert"
METHODS = (METHOD,)


def classify(method, row, point=None):
    if method != METHOD:
        raise ValueError("Unknown Hilbert configuration")
    p = {"minimum_matches": NATIVE} if point is None else point
    return sembind.classify("gs", row, p)


def calibrate(method, rows):
    if method != METHOD:
        raise ValueError("Unknown Hilbert configuration")
    return sembind.calibrate("gs", rows)


def curve(order):
    """Column pairs (u,v) in rank order, following Eq. 5."""
    if not 1 <= order <= 7:
        raise ValueError("Expected an order up to seven")
    path = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
    for level in range(1, order):
        n = 2**level
        path = np.vstack((path[:, ::-1], path + [0, n], path + n, [2 * n - 1, n - 1] - path[:, ::-1]))
    return path


def support(order=6):
    n = 2**order
    xy = curve(order)
    rank = np.empty((n, n), dtype=np.int64)
    i = np.arange(len(xy))
    rank[tuple(xy.T)] = i
    r = np.linalg.norm(np.minimum(xy, n - xy), axis=1) / n
    keep = (r >= 3 / 16) & (r <= 9 / 16) & (i < rank[tuple((-xy % n).T)])
    points = xy[keep]
    pairs = points[: len(points) // 2 * 2].reshape(-1, 2, 2)
    return pairs[np.abs(pairs[:, 1] - pairs[:, 0]).sum(axis=1) == 1]


def transform(z):
    x = np.asarray(z, dtype=np.float64)
    if x.shape != (CHANNELS, SIZE, SIZE) or not np.isfinite(x).all():
        raise ValueError("Expected a single 4 by 64 by 64 latent")
    return np.fft.fft2(x, norm="ortho")


@lru_cache(maxsize=1)
def inverse_rotations():
    """Bilinear interpolation around pixel center 31.5 with zero outside the canvas."""
    t = np.deg2rad(np.arange(-90, 91))[:, None]
    cs, sn = np.cos(t), np.sin(t)
    mid = (SIZE - 1) / 2
    y, x = np.indices((SIZE, SIZE)).reshape(2, -1) - mid
    xp = (cs * x + sn * y + mid).ravel()
    yp = (cs * y - sn * x + mid).ravel()
    base_x, base_y = np.floor(xp).astype(int), np.floor(yp).astype(int)
    dx, dy = xp - base_x, yp - base_y
    rr, cc, ww = [], [], []
    for j, k in ((0, 0), (0, 1), (1, 0), (1, 1)):
        xx, yy = base_x + j, base_y + k
        active = (xx >= 0) & (xx < SIZE) & (yy >= 0) & (yy < SIZE)
        weight = (dx if j else 1 - dx) * (dy if k else 1 - dy)
        rr.append(np.flatnonzero(active))
        cc.append((yy * SIZE + xx)[active])
        ww.append(weight[active])
    return csr_matrix(
        (np.concatenate(ww), (np.concatenate(rr), np.concatenate(cc))),
        shape=(len(xp), SIZE * SIZE),
    )


class Sites:
    def __init__(self, key):
        def rng(token):
            return np.random.default_rng(int.from_bytes(derive(key, token.encode()), "big"))

        candidates = support()
        if len(candidates) != 797:
            raise ValueError("Unexpected Hilbert grid")
        perm = rng("perm").permutation(BITS)
        k = BITS // CHANNELS
        bits, pos = [], []
        for r in range(COPIES):
            lo, hi = (v * len(candidates) // COPIES for v in (r, r + 1))
            pick = rng(f"pair/{r}").choice(hi - lo, k, replace=False)
            for c in range(CHANNELS):
                subset = perm[(c - r) % CHANNELS :: CHANNELS]
                bits.append(rng(f"order/{r}/{c}").permutation(subset))
                pos.append(candidates[np.sort(pick) + lo])
        c = np.tile(np.repeat(np.arange(CHANNELS), k), COPIES)
        p, q = np.concatenate(pos).transpose(1, 2, 0)
        self.anchor = c, *p
        self.partner = c, *q
        self.mirror = c, *(-q % SIZE)
        self.assignment = np.concatenate(bits)
        self.by_bit = np.argsort(self.assignment.reshape(COPIES, BITS), axis=1)
        self.offset = np.exp(-2j * np.pi * rng("angle").random(BITS * COPIES))
        self.owner = rng("owner").integers(0, 2, BITS, dtype=np.uint8)

    def relative(self, z):
        pair = z[(..., *self.partner)] * z[(..., *self.anchor)].conj()
        return pair * self.offset

    def embed(self, z):
        spectrum = transform(z)
        target = 2.0 * self.owner[self.assignment] - 1.0
        error = np.angle(self.relative(spectrum) * target)
        delta = -np.sign(error) * np.maximum(np.abs(error) - math.acos(MARGIN), 0)
        spectrum[self.partner] *= np.exp(1j * delta)
        spectrum[self.mirror] = spectrum[self.partner].conj()
        marked = np.fft.ifft2(spectrum, norm="ortho")
        if np.max(np.abs(marked.imag)) > 1e-10:
            raise ValueError("Hermitian symmetry lost")
        return marked.real

    def decode(self, z):
        x = np.asarray(z, dtype=np.float64)
        if x.shape != (CHANNELS, SIZE, SIZE) or not np.isfinite(x).all():
            raise ValueError("Expected a single finite recovered latent")
        rotated = inverse_rotations() @ x.reshape(CHANNELS, -1).T
        views = rotated.T.reshape(CHANNELS, -1, SIZE, SIZE).swapaxes(0, 1)
        pair = self.relative(np.fft.fft2(views, norm="ortho"))
        unit = np.divide(pair, np.abs(pair), out=np.zeros_like(pair), where=pair != 0)
        power = (unit**2).reshape(len(views), COPIES, CHANNELS, -1)
        sync = np.abs(power.sum(axis=(1, 3))).sum(axis=1)
        which = int(np.argmax(sync))
        votes = unit[which].real.reshape(COPIES, BITS)
        bits = np.median(np.take_along_axis(votes, self.by_bit, axis=1), axis=0) > 0
        return {
            "matches": int((bits == self.owner).sum()),
            "angle": which - 90,
            "alignment": float(sync[which]),
        }


class Adapter:
    def __init__(self, method, backend):
        if method != METHOD:
            raise ValueError("Unknown Hilbert configuration")
        self.backend = backend
        self.sites = lru_cache(maxsize=12)(Sites)

    def issue(self, prompts, key, seeds, indices):
        if not prompts or len(prompts) != len(seeds) or len(indices) != len(seeds):
            raise ValueError("Invalid Hilbert issuance batch")
        z = np.stack([self.sites(key).embed(unmarked(s)) for s in seeds])
        return self.backend.generate(prompts, z)

    def score(self, images, traces, keys):
        if not images or not len(images) == len(traces) == len(keys):
            raise ValueError("Invalid Hilbert verification batch")
        return [self.sites(key).decode(p[50]) for key, p in zip(keys, traces, strict=True)]
