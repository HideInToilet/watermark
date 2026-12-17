"""Balanced additional GS++ and standalone sources. No additional operating points."""

from __future__ import annotations

import argparse
import os
from functools import lru_cache
from pathlib import Path

from experiments.sd21.protocol import digest, hash_bytes

from . import eigen_inputs
from .inputs import PANEL_SHA, panel
from .panels import (
    HUMAN,
    ROOT,
    SCENE,
    SDP_SHA,
    UNSUITABLE,
    coco,
    manifest,
    number,
    rows_by_priority,
    signature,
)
from .suite import load, save_once

FIRST = 200
TOTAL = 500
PUBLIC = ROOT / "expanded.json.gz"


def history():
    reserved = set()
    blocked = set()
    for path in ("sd21/sources.json", "confirm/sources.json", "confirm/holdout.json"):
        for r in load(ROOT.parent / path):
            reserved.add(r["uid"])
            blocked.add(r["sha256"])
    for path in ("sd21/null.json", "confirm/natural900.json"):
        for r in load(ROOT.parent / path):
            reserved.add(int(Path(r["file_name"]).stem))
    return reserved, blocked


def register(base, auxiliary):
    used, seen = history()
    excluded = load(ROOT / "exclusions.json")
    used.update(excluded["COCO"])
    ids = {"val": used, "train": used, "SDP": set(excluded["SDP"]), "SDP-train": set()}
    keys = set()
    seeds = set()
    for group in (*base.values(), *auxiliary.values()):
        for v in group:
            if "issue" in v:
                keys.add((v["key"], v["issue"]))
            seeds.add(v["seed"])
            ids[v["dataset"] if v["dataset"] != "natural" else "val"].add(v["uid"])
            seen.add(v["sha256"])
            if "target_sha" in v:
                seen.add(v["target_sha"])
                ids["train"].add(v["target_uid"])
    return ids, seen, keys, seeds


def verify(rows):
    if len(rows) != TOTAL - FIRST or len(panel()["test"]) != FIRST:
        raise ValueError("Incomplete GS++ extension")
    ids, seen, keys, seeds = register(panel(), load(eigen_inputs.PUBLIC))
    for i, v in enumerate(rows, start=FIRST):
        tag = f"test/{i}"
        key = (v["key"], v["issue"])
        if (
            v["phase"] != "test"
            or v["position"] != i
            or v["key"] != f"test-{i // 20:02d}"
            or v["dataset"] != ("val" if i % 2 == 0 else "SDP")
            or v["seed"] != number("sample/" + tag)
            or v["seed"] in seeds
            or v["issue"] != number("issue/" + tag) % 2**32
            or key in keys
            or not 1 <= v["tokens"] <= 77
        ):
            raise ValueError("Invalid extension metadata")
        keys.add(key)
        seeds.add(v["seed"])
        for kind, uid, sha in (
            (v["dataset"], v["uid"], v["sha256"]),
            ("train", v["target_uid"], v["target_sha"]),
        ):
            if uid in ids[kind] or sha in seen or len(sha) != 64:
                raise ValueError("Repeated or invalid GS++ source")
            ids[kind].add(uid)
            seen.add(sha)
    return rows


def draw(work):
    import pyarrow.parquet as pq
    from transformers import CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(
        os.environ["PILOTBIND_SD21"], subfolder="tokenizer", local_files_only=True
    )

    def tokens(s):
        return tuple(tokenizer.encode(s, verbose=False))

    original = load(work / "prompts.json")
    if manifest(original) != panel():
        raise ValueError("Unrecognized common panel")
    fitting = eigen_inputs.read(work)
    ids, seen, _, _ = register(original, fitting)
    norm, encoded = set(), set()

    def block(s):
        norm.add(signature(s))
        encoded.add(tokens(s))

    for group in (*original.values(), *fitting.values()):
        for row in group:
            for field in ("text", "target"):
                if field in row:
                    block(row[field])

    source = work / "assets/sdp_eval.parquet"
    if hash_bytes(source.read_bytes()) != SDP_SHA:
        raise ValueError("Changed SDP evaluation split")
    sdp = [
        {"dataset": "SDP", "uid": j, "caption": None, "text": r.strip()}
        for j, r in enumerate(pq.read_table(source)["Prompt"].to_pylist())
    ]
    root = Path(os.environ["PILOTBIND_NULL_IMAGES"]).parent
    val, train = coco(root, "val"), coco(root, "train")
    # Exclude alternative captions of every registered historical COCO item.
    for group in (val, train):
        for row in group:
            if row["uid"] in ids["val"]:
                block(row["text"])
    for row in sdp:
        if row["uid"] in ids["SDP"]:
            block(row["text"])
    pools = {
        "val": iter(rows_by_priority(val, "coco")),
        "train": iter(rows_by_priority(train, "alternate")),
        "SDP": iter(rows_by_priority(sdp, "sdp")),
    }

    def take(group):
        for row in pools[group]:
            t = row["text"]
            if row["uid"] in ids[group] or not 16 <= len(t) <= 360 or UNSUITABLE.search(t):
                continue
            if group == "SDP" and (HUMAN.search(t) or not SCENE.search(t)):
                continue
            sha = hash_bytes(t.encode())
            if sha in seen or signature(t) in norm:
                continue
            seq = tokens(t)
            if len(seq) > 77 or seq in encoded:
                continue
            ids[group].add(row["uid"])
            seen.add(sha)
            norm.add(signature(t))
            encoded.add(seq)
            return {**row, "sha256": sha, "tokens": len(seq)}
        raise ValueError(f"Insufficient unused prompts in {group}")

    rows = []
    for i in range(FIRST, TOTAL):
        r = take("val" if i % 2 == 0 else "SDP")
        t = take("train")
        tag = f"test/{i}"
        rows.append(
            {
                **r,
                "phase": "test",
                "position": i,
                "target": t["text"],
                "target_sha": t["sha256"],
                "target_uid": t["uid"],
                "target_caption": t["caption"],
                "key": f"test-{i // 20:02d}",
                "seed": number("sample/" + tag),
                "issue": number("issue/" + tag) % 2**32,
            }
        )
    return {"test": rows}


@lru_cache(maxsize=1)
def entire():
    data = load(PUBLIC)
    if data["base"] != PANEL_SHA or digest(data["test"]) != data["digest"]:
        raise ValueError("Unrecognized GS++ source extension")
    return panel()["test"] + verify(data["test"])


def expanded_prompts(work):
    from .inputs import prompts

    original = prompts(work, "test")
    data = load(work / "expanded_prompts.json")
    if original is None or manifest(data)["test"] != entire()[FIRST:]:
        raise ValueError("Changed GS++ extension")
    for r in data["test"]:
        if (
            hash_bytes(r["text"].encode()) != r["sha256"]
            or hash_bytes(r["target"].encode()) != r["target_sha"]
        ):
            raise ValueError("Unrecognized prompt or replacement text")
    return original + data["test"]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    data = draw(args.work)
    rows = verify(manifest(data)["test"])
    out = {"base": PANEL_SHA, "test": rows, "digest": digest(rows)}
    if PUBLIC.exists() and load(PUBLIC) != out:
        raise ValueError("Unexpected extension order")
    save_once(args.work / "expanded_prompts.json", data)
    save_once(args.work / "expanded.json.gz", out)
    print("balanced extension", len(rows), out["digest"])


if __name__ == "__main__":
    main()
