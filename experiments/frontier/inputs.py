"""Validate texts and digests for all approved blinded evaluation inputs."""

import gzip
import json
from functools import lru_cache
from pathlib import Path

from experiments.sd21.protocol import hash_bytes

from .panels import ROOT, audit, manifest

PANEL_SHA = "14fbfbe477c0c771c1b80b2470d376e387a34d508c726f0a4a3170661ceed0f4"


@lru_cache(maxsize=1)
def panel():
    raw = gzip.decompress((ROOT / "panel.json.gz").read_bytes())
    if hash_bytes(raw) != PANEL_SHA:
        raise ValueError("Changed panel or split")
    table = json.loads(raw)
    audit(table)
    return table


def prompts(work: Path, phase: str):
    table = json.loads((work / "prompts.json").read_bytes())
    if manifest(table) != panel():
        raise ValueError("Unrecognized input panel")
    selected = table[phase]
    for r in selected:
        if r["dataset"] == "natural":
            if Path(r["file"]).name != r["file"] or "text" in r or "target" in r:
                raise ValueError("Unexpected natural control")
            continue
        if hash_bytes(r["text"].encode()) != r["sha256"]:
            raise ValueError("Unexpected prompt")
        if ("target" in r) != ("target_sha" in r):
            raise ValueError("Unexpected substitution field")
        if "target" in r and hash_bytes(r["target"].encode()) != r["target_sha"]:
            raise ValueError("Unexpected replacement prompt")
    return selected
