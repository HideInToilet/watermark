"""Public panel conventions and authenticated identifiers for the paired study."""

from __future__ import annotations

import gzip
import importlib
import json
from pathlib import Path

from experiments.sd21.protocol import digest, hash_bytes
from experiments.sd21.run import write_locked

from .inputs import PANEL_SHA
from .panels import ROOT, secret

EDITS = ("jpeg70", "blur3", "noise001", "median7", "resize05")
BENIGN = ("clean", *EDITS)
ATTACKS = ("reprompt_sd21", "reprompt_sd15")
QUERY = (*BENIGN, *ATTACKS)
OBSERVATIONS = (*QUERY, "wrong_key")
HANDLERS = {
    "pilot": ("pilotbind", "pilotbind_2p"),
    "sembind": ("gs_s", "gspp_s", "prc_s", "tr_s", "gs", "gspp", "prc", "tr", "prc512_s", "prc512"),
    "tripwire": ("tripwire_gspp", "tripwire_prc"),
    "seal": ("seal", "seal42"),
    "semantic": ("semantic8", "semantic16", "semantic32"),
    "eigen": ("eigen_full", "eigen_fourier", "eigen_learned"),
    "geometry": ("gcos_gspp", "gcos_prc", "lspd_gspp", "lspd_prc"),
    "pgid": ("pgid_gspp", "pgid_prc", "pgid_gs"),
    "csguard": ("csguard",),
    "hilbert": ("hilbert",),
    "suppression": ("suppression", "suppression_sign"),
    "law": ("law", "law_circular"),
    "fari": ("fari_gs", "fari_tr"),
}
FAMILY = {m: family for family, names in HANDLERS.items() for m in names}
DERIVED = {m: m.split("_")[-1] for m in FAMILY if FAMILY[m] in {"geometry", "pgid", "fari"}}
DERIVED["suppression_sign"] = "suppression"
DERIVED["law_circular"] = "law"
SPLITS = ("dev", "cal", "null_cal", "test", "null_test")
STUDY = "pilotbind-paired-sd21-20261217"
LOCK = ROOT / "lock.json"
DIRECT = ("pilotbind", "gs_s", "gspp_s", "seal", "tripwire_gspp", "tripwire_prc")


def family(method):
    return importlib.import_module("." + FAMILY[method], __package__)


def origin(method):
    if method not in FAMILY:
        raise ValueError("Unknown verification scheme")
    return DERIVED.get(method, method)


def needs_dino(method):
    return FAMILY[method] in ("tripwire", "pilot") or method.endswith("_s")


def can_identify(method):
    return origin(method) in {
        "pilotbind",
        "pilotbind_2p",
        "gspp",
        "prc",
        "gspp_s",
        "prc_s",
        "tripwire_prc",
        "tripwire_gspp",
    }


def can_report(method):
    return FAMILY[method] in ("pilot", "tripwire", "geometry", "pgid")


def issuer_key(method, row, *, wrong=False):
    phase = row["phase"]
    if phase not in SPLITS:
        raise ValueError("Unknown key schedule")
    block = int(row["key"].split("-")[-1])
    if phase.startswith("null_"):
        if wrong:
            raise ValueError("No wrong-issuer query for an unmarked control")
        # Negative calibration gets independent keys. Negative confirmation
        # reuses each of the ten real test keys on 50 natural + 50 generated images.
        label = "test" if phase == "null_test" else "null_cal"
    else:
        label = phase
        if wrong:
            n = {"dev": 2, "cal": 4, "test": 10}[phase]
            block = (block + 1) % n
    issuer = "pilotbind" if method == "pilotbind_2p" else origin(method)
    return secret(f"issuer/{issuer}/{label}-{block:02d}")


def load(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def save_once(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_locked(path, record, compressed=path.suffix == ".gz")


def code_files():
    base = ROOT.parents[1]
    files = [
        *sorted((base / "pilotbind").glob("*.py")),
        *sorted((base / "pilotbind/recovery").glob("*.py")),
        base / "pilotbind/policy.json",
        *[ROOT.parent / "sd21" / (s + ".py") for s in ("protocol", "run", "idle")],
        *[
            ROOT / (s + ".py")
            for s in (
                "inputs",
                "panels",
                "controls",
                "suite",
                "points",
                "run",
                "study",
                "assets",
                "recover",
                "pilot",
                "tripwire",
                "tripwire_polar",
                "sembind",
                "sembind_signs",
                "geometry",
                "pgid",
                "csguard",
                "seal",
                "semantic",
                "pools",
                "eigen",
                "eigen_inputs",
                "eigen_codec",
                "eigen_prepare",
                "eigen_fit",
                "quality",
                "inference",
                "hilbert",
                "suppression",
                "orthogonal",
                "law",
                "fari",
            )
        ],
        ROOT / "protocol.md",
        ROOT / "design.md",
        ROOT / "environment.json",
        ROOT / "receiver.json",
        ROOT / "orthogonal.json",
        ROOT / "exclusions.json",
    ]
    return {
        str(f.relative_to(base).as_posix()): hash_bytes(f.read_bytes().replace(b"\r\n", b"\n"))
        for f in files
    }


def specification():
    return {
        "study": STUDY,
        "panel": PANEL_SHA,
        "code": code_files(),
        "methods": sorted(FAMILY),
        "carriers": DERIVED,
        "observations": list(OBSERVATIONS),
    }


def fingerprint(phase):
    if phase == "dev":
        return "development"
    frozen = load(LOCK)
    current = specification()
    if frozen != current:
        mismatch = [k for k, v in current["code"].items() if frozen["code"].get(k) != v]
        raise ValueError(f"Frozen methods or source changed: {mismatch}")
    return digest(frozen)


def name(work: Path, phase: str, method: str, first: int):
    return work / "scores" / method / phase / f"{first:04d}.json.gz"


def tasks_for(method, phase):
    if method not in FAMILY or phase not in SPLITS:
        raise ValueError("Unrecognized input group")
    if phase.startswith("null_"):
        return ("unmarked",)
    if phase == "cal":
        return ("clean",)
    return QUERY if method == "seal42" else OBSERVATIONS


def make_record(method, panel_rows, scores, signature, runtime):
    if not scores:
        raise ValueError("Missing verification data")
    data = {
        "signature": signature,
        "method": method,
        "phase": panel_rows[0]["phase"],
        "first": panel_rows[0]["position"],
        "scores": scores,
        "runtime": runtime,
    }
    return {**data, "digest": digest(data)}


def validate_record(record, method, rows, signature):
    if (
        not rows
        or record["signature"] != signature
        or record["method"] != method
        or record["phase"] != rows[0]["phase"]
        or record["first"] != rows[0]["position"]
        or record["digest"] != digest({k: v for k, v in record.items() if k != "digest"})
    ):
        raise ValueError("Unrecognized batch")
    tasks = tasks_for(method, record["phase"])
    wanted = [(r["position"], task) for task in tasks for r in rows]
    found = [(r["position"], r["task"]) for r in record["scores"]]
    if wanted != found:
        raise ValueError("Missing, duplicate or misplaced query")
    hashes = {}
    for item in record["scores"]:
        pos = item["position"]
        if len(item["query"]) != 64 or len(item["trace"]) != 64 or not isinstance(item["raw"], dict):
            raise ValueError("Invalid evidence")
        if item["task"] == "clean":
            hashes[pos] = item["query"], item["trace"]
        if item["task"] == "wrong_key" and hashes[pos] != (item["query"], item["trace"]):
            raise ValueError("Wrong-key comparison must use the signed original")
    return record["scores"]
