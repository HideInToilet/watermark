"""Validate sealed SD2.1 measurements, then reconstruct the frozen benign calibration."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import numpy as np

from pilotbind.blind import Observation
from pilotbind.channel import BANDS, INSTANCE, WEIGHTS
from pilotbind.decision import Policy, decide

from .calibrate import fit
from .protocol import ARMS, CHUNKS, GROUPS, N_NULL, NULL_HASH, ROOT, blocks, hash_bytes, source_table
from .run import load_block

ACQUISITION = "b6209275f93acc2ec89cfac41080d62bf596177f"
PIN = "92b5ad9b21e9d83fd9d0d79a00c21fcc79e0fcc204574b101ff91215e9844d11"
HOME = ROOT.parents[1]
ARCHIVE = HOME / "evidence" / "sd21"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def check_obs(x, arm):
    single = arm == "instance"
    if x.status == "no_sign":
        require(x == Observation("no_sign"), "Invalid empty observation")
        return
    require(x.status in ("decoded", "low_information", "degenerate"), "Unexpected acquisition failure")
    require(type(x.index) is int and 0 <= x.index < 2**32, "Invalid decoded index")
    if x.status == "degenerate":
        require(x == Observation("degenerate", x.index), "Invalid partial observation")
        return
    r = x.reading
    require(r.instance_only is single, "Inconsistent issuer arm")
    require(
        len(x.path.transfer) == 256 and len(x.path.residual) == 192 and abs(x.path.late) <= 1.0,
        "Invalid path dimensions",
    )
    require(np.isfinite(x.path.residual).all(), "Non-finite residual")
    x.path.direction()
    require(0 <= x.pc["bits"] <= 128 and 0.0 <= x.pc["cos"] <= 2.0, "Invalid consistency measurement")
    require(set(r.bands) == {name for name, _, _ in BANDS}, "Invalid spectral bands")
    for name, mask, gamma in BANDS:
        band = r.bands[name]
        require(
            band.n == int(mask.sum()) and band.gamma == gamma and band.residual > 0.0,
            "Band specification mismatch",
        )
    if x.status == "low_information":
        require(not r.scores and r.information <= 1e-6, "Inconsistent low information")
        return
    weights = INSTANCE if single else WEIGHTS
    require(
        set(r.scores) == set(weights) | {"pooled"} and r.information > 1e-6,
        "Missing content score or invalid information",
    )
    weighted = sum(w * r.scores[k] for k, w in weights.items())
    require(abs(r.scores["pooled"] - weighted) < 1e-9, "Incoherent pooled score")
    require(len(r.cells) == (0 if single else 16), "Invalid cell count")
    if not single:
        require(abs(float(np.mean(r.cells)) - r.scores["local_grid"]) < 1e-9, "Incoherent local scores")


def validate(rows, group, block, indices, arm, table, *, conditions=None):
    if conditions is None:
        conditions = GROUPS[group]
    expected = {(i, table[i]["uid"], c) for i in indices for c in conditions}
    actual = {(r["position"], r["uid"], r["condition"]) for r in rows}
    require(
        actual == expected and len(rows) == len(expected), "Missing, duplicate or misassigned query"
    )
    for r in rows:
        require((r["group"], r["block"], r["arm"]) == (group, block, arm), "Inconsistent assignment")
        require(sha(r["query_hash"]), "Missing query receipt")
        audit = r["audit"]
        angles = audit["angles"]
        require(
            set(angles) == set(INSTANCE if arm == "instance" else WEIGHTS)
            and all(abs(v) < 1.000001 for v in angles.values()),
            "Invalid reference angles",
        )
        if r["condition"] == "clean":
            require(
                sha(audit["draft_hash"]) and type(audit["wrong_key_sign"]) is bool,
                "Invalid draft or negative control",
            )
            v = audit["geometry"]
            require(
                v["energy"] > 0 and -1 <= v["low_cos"] <= 1 and -1 <= v["global_cos"] <= 1,
                "Invalid DCT geometry",
            )
        check_obs(Observation.parse(r["observation"]), arm)


def read_group(folder, group, pin=PIN):
    table = source_table()[group]
    results = {a: [] for a in ARMS}
    for block, indices in blocks(group):
        for arm in ARMS:
            rows = load_block(folder / f"{block}-{arm}.json.gz", pin)
            validate(rows, group, block, indices, arm, table)
            results[arm].extend(
                sorted(rows, key=lambda r: (r["position"], GROUPS[group].index(r["condition"])))
            )
    a, b = (results[k] for k in ARMS)
    for left, right in zip(a, b, strict=True):
        if left["condition"] == "clean":
            require(left["audit"]["draft_hash"] == right["audit"]["draft_hash"], "Unpaired draft")
    return results


def equivalent(actual, expected):
    for key, value in actual.to_dict().items():
        other = getattr(expected, key)
        if isinstance(value, (float, tuple)):
            require(np.allclose(value, other, rtol=0.0, atol=1e-12), f"Changed calibration field {key}")
        else:
            require(value == other, f"Changed calibration field {key}")


def calibration(folder=ARCHIVE, pin=PIN):
    rows = read_group(folder, "calibration", pin)
    policy = {}
    for arm in ARMS:
        policy[arm] = Policy.load(folder / f"{arm}.json")
        equivalent(fit(rows[arm], arm, escalation=pin != PIN), policy[arm])
    return rows, policy


def check_natural(folder, policy):
    raw = (ROOT / "null.json").read_bytes().replace(b"\r\n", b"\n")
    require(hash_bytes(raw) == NULL_HASH, "Changed negative control manifest")
    panel = json.loads(raw)
    data = json.loads(gzip.decompress((folder / "natural.json.gz").read_bytes()))
    require(len(data) == len(panel) == N_NULL, "Invalid negative control count")
    for row, ref in zip(data, panel, strict=True):
        require(row["file"] == ref["file_sha256"] and row["id"] == ref["null_idx"], "Wrong null photo")
        obs = Observation.parse(row["observation"])
        check_obs(obs, "main")
        require(decide(obs, policy).verdict == row["verdict"], "Natural decision changed")
    return data


def read_study(folder: Path = ARCHIVE, pin=PIN):
    records, policy = calibration(folder, pin)
    for group in CHUNKS:
        if group == "calibration":
            continue
        for arm, rows in read_group(folder, group, pin).items():
            records[arm].extend(rows)
    return records, policy, check_natural(folder, policy["main"])
