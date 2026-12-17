"""Isometric, keyed feature projection for PilotBind Lite."""

from __future__ import annotations

import math

import numpy as np
from scipy.fft import dct, idct

from pilotbind.carrier import dct_to_latent
from pilotbind.channel import GAMMA, SIZE, WEIGHTS, Sketch, _rng, _sign_vector, half_normal
from pilotbind.descriptors import unit


class Rotation:
    """Two normalized cosine transforms with keyed coordinates and signs.

    Each column has squared norm n, as in the dense Gaussian projection in
    expectation. The transform is a separate encoding, with its own reader.
    """

    def __init__(self, secret, index, n=SIZE):
        generator = _rng(secret, index, "lite|dct2|v1")
        self.indices = generator.permutation(n)
        self.middle, self.last = generator.choice([-1.0, 1.0], (2, n))
        self.scale = math.sqrt(n)

    def apply(self, x):
        x = np.asarray(x, np.float64)
        n = len(self.indices)
        if not 0 < x.shape[-1] <= n or not np.isfinite(x).all():
            raise ValueError("Invalid feature vector")
        v = np.zeros((*x.shape[:-1], n), np.float64)
        v[..., self.indices[: x.shape[-1]]] = x
        middle = self.middle * dct(v, norm="ortho", workers=1)
        return self.scale * self.last * dct(middle, norm="ortho", workers=1)

    def adjoint(self, y):
        y = np.asarray(y, np.float64)
        if y.shape[-1] != len(self.indices) or not np.isfinite(y).all():
            raise ValueError("Invalid projected vector")
        middle = self.middle * idct(self.last * y, norm="ortho", workers=1)
        return self.scale * idct(middle, norm="ortho", workers=1)[..., self.indices]


WIDTHS = {"sscd": (512,), "dinov2": (256,), "local_grid": (16, 128), "phys_lf": (256,)}
WIDTH = sum(math.prod(shape) for shape in WIDTHS.values())


def parts(bundle):
    if set(bundle) != set(WIDTHS) or any(np.shape(bundle[k]) != s for k, s in WIDTHS.items()):
        raise ValueError("Expected four SD 2.1 descriptors")
    for key in WIDTHS:
        feature = unit(bundle[key])
        yield key, feature if key != "local_grid" else feature.ravel() / 4.0


class OrthogonalSketch(Sketch):
    """One rotation per issue number. The four representations use disjoint columns."""

    def __init__(self, secret, index, *, cache=False):
        super().__init__(secret, index)
        self.rotation = Rotation(secret, index)

    def _project(self, bundle, weights):
        if weights != WEIGHTS:
            raise ValueError("Expected four content channels")
        values = np.zeros((19, WIDTH))
        offset = j = 0
        for name, x in parts(bundle):
            if name == "local_grid":
                for row in x.reshape(16, 128):
                    values[j, offset : offset + 128] = 4 * row
                    j += 1
                    offset += 128
            else:
                values[j, offset : offset + x.size] = x
                offset += x.size
                j += 1
        p = self.rotation.apply(values)
        components = {
            "sscd": p[0],
            "dinov2": p[1],
            "local_grid": p[2:18].sum(0) / 4.0,
            "phys_lf": p[18],
        }
        mix = sum(math.sqrt(weights[k]) * v for k, v in components.items())
        return components, list(p[2:18]), mix

    def embed(self, signs, bundle, *, instance_only=False):
        if instance_only:
            raise ValueError("Expected four content channels")
        # Linearity permits a single rotation of the weighted, concatenated input.
        x = np.concatenate([math.sqrt(WEIGHTS[k]) * value for k, value in parts(bundle)])
        g = np.sqrt(1 - GAMMA**2) * self.pilot + GAMMA * self.rotation.apply(x)
        return dct_to_latent(_sign_vector(signs) * half_normal(g)).astype(np.float32)
