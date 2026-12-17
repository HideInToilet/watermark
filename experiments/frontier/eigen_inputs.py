"""Independent receiver fitting inputs for the two EigenMark subspaces."""

from __future__ import annotations

import argparse
import gzip
import os
from pathlib import Path

from experiments.sd21.protocol import hash_bytes

from .inputs import panel
from .panels import (
    HUMAN,
    ROOT,
    SCENE,
    UNSUITABLE,
    coco,
    manifest,
    number,
    rows_by_priority,
    signature,
)
from .suite import load, save_once

TRAIN_SHA = "0bf624e8a81f85a97af6924e406b7e504daf9e3cbf5d893dadd347e2e0759d31"
STAGES = {"basis": 2500, "dimension": 512, "variance": 512}
PUBLIC = ROOT / "eigen_inputs.json.gz"


def build(work):
    import pyarrow.parquet as pq
    from transformers import CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(
        os.environ["PILOTBIND_SD21"], subfolder="tokenizer", local_files_only=True
    )

    def tokens(t):
        return tuple(tokenizer.encode(t, verbose=False))

    train = work / "assets/sdp_train.parquet"
    if hash_bytes(train.read_bytes()) != TRAIN_SHA:
        raise ValueError("Unknown Stable Diffusion Prompts training set")
    source = load(work / "prompts.json")
    if manifest(source) != panel():
        raise ValueError("Unrecognized main panel")
    reserved = set(load(ROOT / "exclusions.json")["COCO"])
    blocked = set()
    for path in ("sd21/sources.json", "confirm/sources.json", "confirm/holdout.json"):
        for v in load(ROOT.parent / path):
            reserved.add(v["uid"])
            blocked.add(v["sha256"])
    seen, encoded = set(), set()
    for rows in source.values():
        for r in rows:
            if r["dataset"] != "SDP":
                reserved.add(r["uid"])
            if "target_uid" in r:
                reserved.add(r["target_uid"])
            for k in ("text", "target"):
                if k in r:
                    seen.add(signature(r[k]))
                    encoded.add(tokens(r[k]))
    raw = pq.read_table(train)["Prompt"].to_pylist()
    pool = [
        {"dataset": "SDP-train", "uid": i, "caption": None, "text": t.strip()}
        for i, t in enumerate(raw)
    ]
    sdp_stream = iter(rows_by_priority(pool, "eigen/sdp"))
    train_coco = coco(Path(os.environ["PILOTBIND_NULL_IMAGES"]).parent, "train")
    coco_stream = iter(rows_by_priority(train_coco, "eigen/coco"))

    def take(scene):
        for item in sdp_stream if scene else coco_stream:
            text = item["text"]
            if not scene and item["uid"] in reserved:
                continue
            if not 16 <= len(text) <= 360 or UNSUITABLE.search(text):
                continue
            if scene and (HUMAN.search(text) or not SCENE.search(text)):
                continue
            sha = hash_bytes(text.encode())
            mark = signature(text)
            if sha in blocked or mark in seen:
                continue
            token_ids = tokens(text)
            if len(token_ids) > 77 or token_ids in encoded:
                continue
            if not scene:
                reserved.add(item["uid"])
            seen.add(mark)
            encoded.add(token_ids)
            return {**item, "sha256": sha, "tokens": len(token_ids)}
        raise ValueError("Insufficient independent fitting prompts")

    result = {}
    for phase, size in STAGES.items():
        result[phase] = [
            {
                **take(phase == "basis" or i % 2 == 1),
                "phase": phase,
                "position": i,
                "seed": number(f"eigen/{phase}/{i}"),
                "marked": phase == "basis" and i >= 2100,
            }
            for i in range(size)
        ]
    return result


def verify(data):
    if set(data) != set(STAGES):
        raise ValueError("Unknown fitting group")
    main = panel()
    blocked = {r[k] for rows in main.values() for r in rows for k in ("sha256", "target_sha") if k in r}
    ids = {("train", r["target_uid"]) for rows in main.values() for r in rows if "target_uid" in r}
    ids.update(("train", r["uid"]) for rows in main.values() for r in rows if r["dataset"] == "train")
    for phase, size in STAGES.items():
        rows = data[phase]
        if len(rows) != size:
            raise ValueError("Missing receiver fitting sample")
        for i, r in enumerate(rows):
            uid = r["dataset"], r["uid"]
            if (
                uid in ids
                or r["sha256"] in blocked
                or r["phase"] != phase
                or r["position"] != i
                or r["marked"] != (phase == "basis" and i >= 2100)
                or r["dataset"] != ("SDP-train" if phase == "basis" or i % 2 else "train")
                or not 1 <= r["tokens"] <= 77
                or r["seed"] != number(f"eigen/{phase}/{i}")
            ):
                raise ValueError("Overlapping or invalid receiver fitting sample")
            ids.add(uid)
            blocked.add(r["sha256"])
    return data


def read(work):
    data = load(work / "eigen_prompts.json")
    if verify(manifest(data)) != load(PUBLIC):
        raise ValueError("Unrecognized auxiliary panel")
    for group in data.values():
        for v in group:
            if hash_bytes(v["text"].encode()) != v["sha256"]:
                raise ValueError("Changed fitting prompt")
    return data


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    a = cli.parse_args()
    data = build(a.work)
    public = verify(manifest(data))
    if PUBLIC.exists() and load(PUBLIC) != public:
        raise ValueError("Changed receiver panel")
    save_once(a.work / "eigen_prompts.json", data)
    out = a.work / "eigen_inputs.json.gz"
    save_once(out, public)
    print(STAGES, hash_bytes(gzip.decompress(out.read_bytes())))


if __name__ == "__main__":
    main()
