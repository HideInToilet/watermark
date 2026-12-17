"""Immutable source tables and natural-image controls for the held-out evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.sd21.archive import require
from experiments.sd21.protocol import ROOT as PILOT_ROOT
from experiments.sd21.protocol import hash_bytes, source_table

from .run import COHORTS, ROOT, table

HOLDOUT_HASH = "0eed45c5e8659e5eb4195c2e9c74a2553c15deced736c32248309f15c8d25555"
PHOTO_HASH = "68cba949eaf455db830a676fb104475c19e39f984f42112574a0ef4671365335"
N_HOLDOUT = 32
N_PHOTO = 900


def pinned(name, sha):
    raw = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
    require(hash_bytes(raw) == sha, f"Changed manifest {name}")
    return json.loads(raw)


def holdout_table():
    rows = pinned("holdout.json", HOLDOUT_HASH)
    groups = {c: [r for r in rows if r["group"] == c] for c in COHORTS}
    require(
        len(rows) == len(COHORTS) * N_HOLDOUT and all(len(r) == N_HOLDOUT for r in groups.values()),
        "Incomplete final panel",
    )
    previous = [r for sets in (source_table(), table()) for group in sets.values() for r in group]
    for field in ("uid", "sha256"):
        values = {r[field] for r in rows}
        require(
            len(values) == len(rows) and values.isdisjoint(r[field] for r in previous),
            "Held-out source overlap",
        )
    return groups


def holdout_blocks():
    for b in range(N_HOLDOUT // 4):
        yield f"holdout-{b:02d}", list(range(b * 4, b * 4 + 4))


def photos():
    rows = pinned("natural900.json", PHOTO_HASH)
    pilot = json.loads((PILOT_ROOT / "null.json").read_bytes())
    require(
        len(rows) == N_PHOTO and [v["position"] for v in rows] == list(range(N_PHOTO)),
        "Incomplete natural-image control",
    )
    for field in ("file_name", "file_sha256"):
        require(len({x[field] for x in pilot + rows}) == N_PHOTO + 100, "Photo reused")
    require(all(Path(x["file_name"]).name == x["file_name"] for x in rows), "Invalid image name")
    return rows
