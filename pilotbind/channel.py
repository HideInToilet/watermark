"""Continuous spectral content binding and gain-aware readout in DCT coordinates."""

from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

from .carrier import dct_radial_grid, dct_to_latent
from .descriptors import unit

SIZE = 4 * 64 * 64
RADIUS = dct_radial_grid()
RADIUS.flags.writeable = False
SHELL = RADIUS >= 24
# Frequency support, then mixing strength. The first band is reserved for the pilot.
BANDS = tuple(
    (name, (RADIUS >= lo) & (RADIUS < hi), strength)
    for name, lo, hi, strength in (
        ("core", 0, 12, 0.0),
        ("low", 12, 24, 0.30),
        ("middle", 24, 40, 0.45),
        ("high", 40, np.inf, 0.55),
    )
)
GAMMA = sum(mask * strength for _, mask, strength in BANDS)
GAMMA.flags.writeable = False
WEIGHTS = MappingProxyType({"sscd": 0.35, "dinov2": 0.25, "local_grid": 0.2, "phys_lf": 0.2})
INSTANCE = MappingProxyType({"sscd": 1.0})
MIN_SIGNED_Z = 2.5


def _rng(secret: bytes, index: int, tag: str) -> np.random.Generator:
    if type(index) is not int or not 0 <= index < 2**32:
        raise ValueError("Expected unsigned 32-bit index")
    msg = b"pilotbind|v1|" + index.to_bytes(4, "big") + b"|" + tag.encode("ascii")
    seed = hmac.digest(secret, msg, hashlib.sha256)[:16]
    return np.random.default_rng(int.from_bytes(seed, "big"))


def half_normal(g: np.ndarray) -> np.ndarray:
    return ndtri(0.5 * (1.0 + np.clip(ndtr(g), 1e-12, 1.0 - 1e-12)))


def _rank_alignment(x: np.ndarray, pilot: np.ndarray) -> float:
    ranks = rankdata(np.abs(x), method="average")
    return float(ndtri((ranks - 0.5) / x.size) @ pilot / np.linalg.norm(pilot))


def _sign_vector(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    if x.shape != (SIZE,) or not (np.abs(x) == 1.0).all():
        raise ValueError("Expected a full binary sign vector")
    return x


@dataclass(frozen=True)
class Band:
    n: int
    gamma: float
    rank_z: float
    signed_z: float
    gain: float
    residual: float

    @property
    def active(self) -> bool:
        return self.gamma > 0 and self.signed_z >= MIN_SIGNED_Z and self.gain > 1e-4

    @property
    def information(self) -> float:
        if not self.active:
            return 0.0
        return self.n * (self.gain * self.gamma) ** 2 / self.residual


@dataclass(frozen=True)
class Reading:
    scores: dict[str, float]
    cells: tuple[float, ...]
    bands: dict[str, Band]
    all_z: float
    shell_z: float
    instance_only: bool

    @property
    def information(self) -> float:
        return sum(b.information for b in self.bands.values())

    def se(self, channel: str, candidate: float) -> float:
        """First-order standard error at a candidate cosine with the observed active bands.

        The projection is shared between pilot estimation and readout. The second
        term is essential away from zero cosine. See docs/theory.md.
        """
        weights = INSTANCE if self.instance_only else WEIGHTS
        share = {"pooled": 1.0, **weights}
        if not self.instance_only:
            share["cell"] = weights["local_grid"] / 16.0
        alpha = share[channel]
        total = self.information
        if total <= 1e-6:
            return math.inf
        extra = sum(
            b.information * (b.gamma * candidate) ** 2 / ((1.0 - b.gamma**2) * b.residual)
            for b in self.bands.values()
            if b.active
        )
        return math.sqrt(1.0 / (alpha * total) + extra / total**2)


class Sketch:
    """One ephemeral projection family for a single decoded index.

    The cache is optional, process-local and restricted to this index. Never
    identify an unknown query by looking up a saved draft or a preselected index.
    """

    def __init__(self, secret: bytes, index: int, *, cache: bool = False):
        self._secret = secret
        self.index = index
        self.pilot = _rng(secret, index, "pilot_g0").standard_normal(SIZE)
        self._cache = {} if cache else None

    def _matrix(self, tag: str, width: int) -> np.ndarray:
        key = (tag, width)
        if self._cache is not None and key in self._cache:
            return self._cache[key]
        rng = _rng(self._secret, self.index, "proj|" + tag)
        matrix = rng.standard_normal((SIZE, width), dtype=np.float32)
        if self._cache is not None:
            self._cache[key] = matrix
        return matrix

    def _project(self, bundle: dict, weights) -> tuple[dict, list, np.ndarray]:
        if set(bundle) != set(weights):
            raise ValueError("The descriptor set does not match the selected carrier")
        mix = np.zeros(SIZE)
        components, cells = {}, []
        for key, alpha in weights.items():
            feature = unit(bundle[key])
            if key == "local_grid":
                if feature.ndim != 2 or feature.shape[0] != 16:
                    raise ValueError("The local descriptor requires 16 cells")
                for j, cell in enumerate(feature):
                    g = self._matrix(f"{key}|cell{j:02d}", cell.size)
                    cells.append((g @ cell.astype(np.float32)).astype(np.float64))
                x = np.sum(cells, axis=0) / 4.0
            else:
                if feature.ndim != 1:
                    raise ValueError("Expected a global descriptor")
                x = (self._matrix(key, feature.size) @ feature.astype(np.float32)).astype(np.float64)
            components[key] = x
            mix += math.sqrt(alpha) * x
        return components, cells, mix

    def reference(self, signs: np.ndarray) -> np.ndarray:
        """Content-independent pilot template in DCT coordinates."""
        return _sign_vector(signs) * half_normal(self.pilot)

    def draft(self, signs: np.ndarray) -> np.ndarray:
        return dct_to_latent(self.reference(signs)).astype(np.float32)

    def embed(self, signs: np.ndarray, bundle: dict, *, instance_only: bool = False) -> np.ndarray:
        _, _, signal = self._project(bundle, INSTANCE if instance_only else WEIGHTS)
        g = np.sqrt(1.0 - GAMMA**2) * self.pilot + GAMMA * signal
        return dct_to_latent(_sign_vector(signs) * half_normal(g)).astype(np.float32)

    def observe(
        self,
        coefficients: np.ndarray,
        recovered_signs: np.ndarray,
        bundle: dict,
        *,
        instance_only: bool = False,
    ) -> Reading:
        """Read only after blind index recovery. Coefficients must be the full DCT endpoint."""
        w = np.asarray(coefficients, np.float64)
        if w.shape != (SIZE,) or not np.isfinite(w).all():
            raise ValueError("Invalid endpoint")
        sig = _sign_vector(recovered_signs)
        weights = INSTANCE if instance_only else WEIGHTS
        bands = {}
        # Construct the linear readout once. All feature and cell estimates share it.
        operator = np.zeros(SIZE)
        for name, mask, gamma in BANDS:
            p = self.pilot[mask]
            signed = sig[mask] * w[mask]
            u = (signed - signed.mean()) / (signed.std() + 1e-12)
            pp = float(p @ p)
            beta = float(u @ p) / pp
            gain = max(beta / math.sqrt(1.0 - gamma**2), 0.0)
            residual = u - beta * p
            variance = max(float(np.mean(residual**2)), 1e-4)
            band = Band(
                len(p), gamma, _rank_alignment(w[mask], p), beta * math.sqrt(pp), gain, variance
            )
            bands[name] = band
            if band.active:
                operator[mask] = residual * (gain * gamma / variance)
        total = sum(b.information for b in bands.values())
        scores = {}
        grid = ()
        if total > 1e-6:
            operator /= total
            components, cells, mix = self._project(bundle, weights)
            scores = {k: float(operator @ h) / math.sqrt(weights[k]) for k, h in components.items()}
            scores["pooled"] = float(operator @ mix)
            grid = tuple(float(operator @ x) / math.sqrt(weights["local_grid"] / 16) for x in cells)
        return Reading(
            scores,
            grid,
            bands,
            _rank_alignment(w, self.pilot),
            _rank_alignment(w[SHELL], self.pilot[SHELL]),
            instance_only,
        )
