"""Independent comparison of CLIP ViT-g/14 and ViT-L/14 on the same released RGB."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from experiments.budget import archive, engine, panel, quality
from experiments.budget.protocol import CANDIDATE
from experiments.frontier.report import canonical, encode
from experiments.frontier.suite import load
from experiments.sd21.protocol import digest, hash_bytes

from . import confirmation
from .features import CLIP_SHA, REVISION, server
from .numerical import clip_delta

GROUPS = {"COCO": list(range(0, 500, 2)), "SDP": list(range(1, 500, 2)), "all": list(range(500))}
METHODS = confirmation.BASE[1:]


def compare(scores, blocks):
    out = []
    if set(scores) != set(METHODS) or len(blocks) != 500:
        raise ValueError("Expected five complete release sets")
    for m in METHODS:
        if np.asarray(scores[m]).shape != (500,):
            raise ValueError("Invalid number of CLIP scores")
        for group, ids in GROUPS.items():
            ref = np.asarray(scores["unsigned"])[ids]
            values = np.asarray(scores[m])[ids]
            keys = np.asarray(blocks)[ids]
            r = clip_delta(values, ref, keys)
            diff = clip_delta(np.asarray(scores[CANDIDATE])[ids], values, keys)
            out.append(
                {
                    "method": m,
                    "stratum": group,
                    **r,
                    "lite_minus_method": diff["delta"],
                    "lite_lo": diff["lo"],
                    "lite_hi": diff["hi"],
                }
            )
    return out


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    server()
    os.umask(0o077)
    rows = panel.read(args.work, "test")
    blocks = [r["key"] for r in rows]
    large = {}
    giant = {}
    hashes = {}
    raw = []
    for m in METHODS:
        values, pixels = confirmation.recover(args.work, "clip", m, rows)
        batches = [load(quality.file(args.work, m, i)) for i in range(0, 500, 4)]
        signed = (
            []
            if m == "unsigned"
            else archive.check_observations(
                m, "test", [load(engine.score_file(args.work / "test", m, i)) for i in range(0, 500, 4)]
            )
        )
        observed = [s for s in archive.alignment(m, batches, signed) if s["task"] == "clean"]
        if [r["query"] for r in observed] != pixels or [r["position"] for r in observed] != list(
            range(500)
        ):
            raise ValueError("Different releases or caption order for the two encoders")
        hashes[m] = digest(pixels)
        large[m] = np.array([s["source"] for s in observed])
        giant[m] = values
        raw.extend(
            {
                "method": m,
                "position": i,
                "block": i // 20,
                "stratum": "COCO" if i % 2 == 0 else "SDP",
                "vit_l": float(large[m][i]),
                "vit_g": float(giant[m][i]),
            }
            for i in range(500)
        )
    summary = []
    for name, scores in [("ViT-L/14", large), ("ViT-g/14", giant)]:
        summary.extend({"model": name, **item} for item in compare(scores, blocks))
    dest = args.work / "image_quality/confirmation/matched"
    records = {"prompt_alignment.csv": encode(summary), "prompt_observations.csv": encode(raw)}
    manifest = {
        "pixel_sets": hashes,
        "panel": digest(panel.public()["test"]),
        "clip_g": CLIP_SHA["model.safetensors"],
        "revision": REVISION,
        "metric": "Cosine of normalized image and caption features",
        "repetitions": 50000,
        "seed": 20261218,
        "blocks": 25,
        "hashes": {k: hash_bytes(v) for k, v in records.items()},
    }
    records["prompt_alignment.json"] = canonical(manifest)
    if not args.verify:
        dest.mkdir(parents=True, exist_ok=True)
    for k, content in records.items():
        f = dest / k
        if not args.verify and not f.exists():
            with f.open("xb") as stream:
                stream.write(content)
        if f.read_bytes().replace(b"\r\n", b"\n") != content:
            raise ValueError("Changed quality evidence")
    for s in summary:
        if s["model"] == "ViT-g/14":
            print(s["method"], s["stratum"], *(round(s[k], 6) for k in ("mean", "delta", "lo", "hi")))
    print("verified", digest(manifest))


if __name__ == "__main__":
    main()
