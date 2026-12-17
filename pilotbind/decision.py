"""A single four-state decision with explicit gates and calibration provenance."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from .blind import Observation
from .channel import BANDS, Reading
from .trajectory import normalize

VERSION = "pilotbind-sd21-v1"
W, F, U, N = "Watermarked", "Forged", "Unverified", "Unwatermarked"


@dataclass(frozen=True)
class Policy:
    version: str
    instance_only: bool
    pooled_min: float
    sscd_min: float
    phys_min: float
    cosine_max: float
    bit_max: int
    center: tuple[float, ...]
    distance_max: float
    calibration_digest: str
    content_z: float = 0.0

    def __post_init__(self):
        if self.version != VERSION or type(self.instance_only) is not bool:
            raise ValueError("Incompatible calibration protocol")
        if len(self.center) != 256 or not np.isfinite(self.center).all():
            raise ValueError("Invalid path center")
        if not np.allclose(
            np.linalg.norm(np.asarray(self.center).reshape(4, -1), axis=1), 1.0, atol=1e-6
        ):
            raise ValueError("Path center requires one normalized direction per frequency band")
        if any(
            not math.isfinite(v) or not -1.0 <= v <= 1.0
            for v in (self.pooled_min, self.sscd_min, self.phys_min)
        ):
            raise ValueError("Invalid content threshold")
        if (
            type(self.bit_max) is not int
            or not 0 <= self.bit_max <= 128
            or not 0 <= self.cosine_max <= 2
        ):
            raise ValueError("Invalid consistency limits")
        if (
            not 0.0 <= self.distance_max <= 4.0
            or not isinstance(self.calibration_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", self.calibration_digest) is None
        ):
            raise ValueError("Invalid calibration record")
        if not math.isfinite(self.content_z) or self.content_z < 0.0:
            raise ValueError("Invalid content escalation threshold")

    @classmethod
    def load(cls, path: Path) -> Policy:
        values = json.loads(path.read_bytes())
        return cls(**{**values, "center": tuple(values["center"])})

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Decision:
    verdict: str
    reason: str

    @property
    def accepted(self) -> bool:
        return self.verdict == W


def pilot_failure(reading: Reading) -> str | None:
    if reading.all_z < 5.0:
        return "global_pilot"
    b = reading.bands
    if (
        reading.shell_z < 3.5
        and b["core"].rank_z >= 4.0
        and b["middle"].rank_z < 3.0
        and b["high"].rank_z < 3.0
    ):
        return "shell_pilot"
    return None


def path_distance(x: np.ndarray, center: np.ndarray) -> float:
    return float(np.linalg.norm(normalize(x).ravel() - np.ravel(center)))


def content_thresholds(policy: Policy) -> dict[str, float]:
    thresholds = {"pooled": policy.pooled_min}
    if not policy.instance_only:
        thresholds.update(sscd=policy.sscd_min, phys_lf=policy.phys_min)
    return thresholds


def shortfalls(reading: Reading, policy: Policy) -> dict[str, float]:
    """Standardize each content deficit at its null boundary."""
    return {
        k: (t - reading.scores[k]) / reading.se(k, t) for k, t in content_thresholds(policy).items()
    }


def decide(obs: Observation, policy: Policy, *, use_pc: bool = True, use_path: bool = True) -> Decision:
    """Switches are for paired ablations. Production verification always uses both."""
    if obs.status == "no_sign":
        return Decision(N, "no_sign")
    if obs.status != "decoded" or obs.reading is None:
        return Decision(U, obs.status)
    if type(obs.index) is not int or not 0 <= obs.index < 2**32:
        return Decision(U, "invalid_index")
    r = obs.reading
    if set(r.bands) != {name for name, _, _ in BANDS}:
        return Decision(U, "missing_band")
    if r.instance_only != policy.instance_only:
        raise ValueError("Calibration belongs to another carrier")
    if not math.isfinite(r.information) or r.information <= 1e-6:
        return Decision(U, "low_information")
    if not all(
        math.isfinite(x)
        for x in (
            r.all_z,
            r.shell_z,
            *r.scores.values(),
            *(v for b in r.bands.values() for v in asdict(b).values()),
        )
    ):
        return Decision(U, "nonfinite_readout")
    pilot = pilot_failure(r)
    if pilot:
        return Decision(F, pilot)
    tests = content_thresholds(policy)
    if not tests.keys() <= r.scores.keys():
        return Decision(U, "missing_channel")
    # Conservative nominal one-sided tail split. This does not certify real-image coverage.
    z = float(ndtri(1.0 - 0.025 / len(tests)))
    failed = [k for k, t in tests.items() if r.scores[k] < t]
    if policy.content_z:
        # The empirical envelope only affects escalation, never acceptance.
        deficits = shortfalls(r, policy)
        severe = [k for k in failed if deficits[k] > max(z, policy.content_z) + 1e-12]
    else:
        severe = [k for k in failed if r.scores[k] + z * r.se(k, tests[k]) < tests[k]]
    if severe:
        return Decision(F, "content_" + "_".join(severe))
    if failed:
        return Decision(U, "uncertain_" + "_".join(failed))
    if use_pc:
        if (
            obs.pc is None
            or type(obs.pc.get("bits")) is not int
            or not isinstance(obs.pc.get("cos"), (float, int))
            or not (0 <= obs.pc["cos"] <= 2 and 0 <= obs.pc["bits"] <= 128)
        ):
            return Decision(U, "missing_consistency")
        if obs.pc["cos"] > policy.cosine_max or obs.pc["bits"] > policy.bit_max:
            return Decision(U, "purification_drift")
    if use_path:
        if obs.path is None:
            return Decision(U, "missing_path")
        try:
            distance = path_distance(obs.path.direction(), np.asarray(policy.center))
        except ValueError:
            return Decision(U, "degenerate_path")
        if not math.isfinite(distance) or distance > policy.distance_max:
            return Decision(U, "trajectory_outlier")
    return Decision(W, "verified")
