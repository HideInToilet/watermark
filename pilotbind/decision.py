"""A single four-state decision with explicit gates and calibration provenance."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from .blind import Observation
from .channel import Reading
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

    def __post_init__(self):
        if self.version != VERSION or type(self.instance_only) is not bool:
            raise ValueError("Incompatible calibration protocol")
        if len(self.center) != 256 or not np.isfinite(self.center).all():
            raise ValueError("Invalid path center")
        if not np.allclose(np.linalg.norm(np.asarray(self.center).reshape(4, -1), axis=1), 1., atol=1e-6):
            raise ValueError("Path center requires one normalized direction per frequency band")
        if any(not math.isfinite(v) or not -1. <= v <= 1. for v in
               (self.pooled_min, self.sscd_min, self.phys_min)):
            raise ValueError("Invalid content threshold")
        if type(self.bit_max) is not int or not 0 <= self.bit_max <= 128 or not 0 <= self.cosine_max <= 2:
            raise ValueError("Invalid consistency limits")
        if not 0. <= self.distance_max <= 4. or len(self.calibration_digest) != 64:
            raise ValueError("Invalid calibration record")

    @classmethod
    def load(cls, path: Path) -> "Policy":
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
    if reading.all_z < 5.:
        return "global_pilot"
    b = reading.bands
    if (reading.shell_z < 3.5 and b["core"].rank_z >= 4.
            and b["middle"].rank_z < 3. and b["high"].rank_z < 3.):
        return "shell_pilot"
    return None


def path_distance(x: np.ndarray, center: np.ndarray) -> float:
    return float(np.linalg.norm(normalize(x).ravel() - np.ravel(center)))


def decide(obs: Observation, policy: Policy, *, use_pc: bool = True, use_path: bool = True) -> Decision:
    """Switches are for paired ablations. Production verification always uses both."""
    if obs.status == "no_sign":
        return Decision(N, "no_sign")
    if obs.status != "decoded" or obs.reading is None:
        return Decision(U, obs.status)
    r = obs.reading
    if r.instance_only != policy.instance_only:
        raise ValueError("Calibration belongs to another carrier")
    if not math.isfinite(r.information) or r.information <= 1e-6:
        return Decision(U, "low_information")
    if not all(math.isfinite(x) for x in (r.all_z, r.shell_z, *r.scores.values(),
                                          *(v for b in r.bands.values() for v in asdict(b).values()))):
        return Decision(U, "nonfinite_readout")
    pilot = pilot_failure(r)
    if pilot:
        return Decision(F, pilot)
    tests = {"pooled": policy.pooled_min}
    if not policy.instance_only:
        tests.update(sscd=policy.sscd_min, phys_lf=policy.phys_min)
    if not tests.keys() <= r.scores.keys():
        return Decision(U, "missing_channel")
    # Conservative nominal one-sided tail split. This does not certify real-image coverage.
    z = float(ndtri(1. - .025 / len(tests)))
    failed = [k for k, t in tests.items() if r.scores[k] < t]
    severe = [k for k in failed if r.scores[k] + z * r.se(k, tests[k]) < tests[k]]
    if severe:
        return Decision(F, "content_" + "_".join(severe))
    if failed:
        return Decision(U, "uncertain_" + "_".join(failed))
    if use_pc:
        if obs.pc is None or not (0 <= obs.pc["cos"] <= 2 and 0 <= obs.pc["bits"] <= 128):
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
