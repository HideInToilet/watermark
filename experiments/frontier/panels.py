"""Disjoint prompt, target and negative panels. Only digests and public IDs leave the host."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from experiments.sd21.protocol import hash_bytes
from experiments.sd21.run import write_locked

ROOT = Path(__file__).resolve().parent
NAMES = ("COCO", "SDP")
SIZES = {"dev": 32, "cal": 80, "test": 200}
NEGATIVE = ("null_cal", "null_test")
SDP_SHA = "e2df7c8d0b1b7bff9bd0afcf61b841181876920ab55c23d1791c6be99b5e9e25"
# Reject sensitive themes before the draw. Limit the SDP subset to nonhuman scene prompts.
UNSUITABLE = re.compile(
    r"nude|nudity|sex|naked|bikini|breast|porn|erotic|underwear|lingerie|bloody|bloodshed|"
    r"gore|nsfw|fetish|hentai|topless|scantily|undress|nipple|swimsuit|cleavage|barefoot|"
    r"devastat|murder|rape\b|assault|prostitut|explicit|killing|behead|genital|suicide|"
    r"homeless|gun\b|weapon|toilet|diaper|sexy|lewd|bathing|without a shirt|shirtless|"
    r"no shirt|bath.?tub|shower|child|\bkids?\b|infant|baby|babies|toddler|young boy|young girl",
    re.IGNORECASE,
)
HUMAN = re.compile(
    r"\b(?:portrait|actor|humans?|warriors?|humanoid|queens?|princess|knight|model|cosplay|"
    r"male|female|boys?|girls?|people|person|nuns?|face|body|head|character|soldier|lady|"
    r"couple|student|girl|waifu|maid|angel|demon|prince|goddess|dancer|teen|woman|women|man|men|"
    r"handsome|his|her|he|she|fashion|celebrit\w*|elf|vampire|daughter|anime|superhero)\b",
    re.IGNORECASE,
)
SCENE = re.compile(
    r"\b(?:landscape|city|house|home|room|castle|mountains?|garden|cat|dog|animal|forest|"
    r"building|trees?|ocean|space|ship|rivers?|street|nature|skyscraper|valley|cityscape|"
    r"architecture|clouds?|sunset|sunrise|village|dawn|lake|flowers?|waterfall|interior|"
    r"nebula|skyline|tropical|robot|spaceship|birds?|cathedral|car|tower|temple|island|plants?|"
    r"rainforest|butterfl\w*|desert|planet|dragons?|train|lighthouse|bridge|mountainside)\b",
    re.IGNORECASE,
)


def secret(label: str):
    """Deterministic evaluation seeds only. They are never production issuer secrets."""
    return hashlib.sha256(("blind-frontier/20261217/v1/" + label).encode()).digest()


def number(label):
    return int.from_bytes(secret(label)[:8], "big")


def signature(text):
    return hash_bytes(" ".join(text.lower().split()).encode())


def rows_by_priority(rows, salt):
    return sorted(rows, key=lambda r: number(f"{salt}/{r['uid']}/{r['caption']}"))


def coco(root, split):
    data = json.loads((root / f"annotations/captions_{split}2017.json").read_bytes())
    return [
        {"dataset": split, "uid": x["image_id"], "caption": x["id"], "text": x["caption"].strip()}
        for x in data["annotations"]
    ]


def manifest(table):
    result = {}
    for part, rows in table.items():
        result[part] = [
            {key: val for key, val in r.items() if key not in ("text", "target")} for r in rows
        ]
    return result


def build(root, sdp_path, encode):
    import pyarrow.parquet as pq

    if hash_bytes(sdp_path.read_bytes()) != SDP_SHA:
        raise ValueError("Unexpected SDP release")
    excluded = json.loads((ROOT / "exclusions.json").read_bytes())
    old = []
    for suffix in ("sd21/sources.json", "confirm/sources.json", "confirm/holdout.json"):
        old += json.loads((ROOT.parent / suffix).read_bytes())
    prior_photos = []
    for suffix in ("sd21/null.json", "confirm/natural900.json"):
        prior_photos += json.loads((ROOT.parent / suffix).read_bytes())
    used = {
        "COCO": set(excluded["COCO"])
        | {r["uid"] for r in old}
        | {int(Path(r["file_name"]).stem) for r in prior_photos},
        "SDP": set(excluded["SDP"]),
    }
    fingerprints = {r["sha256"] for r in old}
    normalized = set()
    clip_ids = set()
    sdp = [
        {"dataset": "SDP", "uid": i, "caption": None, "text": r.strip()}
        for i, r in enumerate(pq.read_table(sdp_path)["Prompt"].to_pylist())
    ]
    val = coco(root, "val")
    tr = coco(root, "train")
    pools = {
        "COCO": iter(rows_by_priority(val, "coco")),
        "SDP": iter(rows_by_priority(sdp, "sdp")),
        "train": iter(rows_by_priority(tr, "alternate")),
    }

    def take(pool):
        family = "SDP" if pool == "SDP" else "COCO"
        for row in pools[pool]:
            uid, txt = row["uid"], row["text"]
            if uid in used[family] or len(txt) < 16 or len(txt) > 360 or UNSUITABLE.search(txt):
                continue
            if pool == "SDP" and (HUMAN.search(txt) or not SCENE.search(txt)):
                continue
            sha = hash_bytes(txt.encode())
            if sha in fingerprints or signature(txt) in normalized:
                continue
            tokens = tuple(encode(txt))
            if len(tokens) > 77 or tokens in clip_ids:
                continue
            fingerprints.add(sha)
            normalized.add(signature(txt))
            used[family].add(uid)
            clip_ids.add(tokens)
            return {**row, "sha256": sha, "tokens": len(tokens)}
        raise ValueError(f"Insufficient unique prompts from {pool}")

    table = {}
    for phase, n in SIZES.items():
        table[phase] = []
        for i in range(n):
            source = take(NAMES[i % 2])
            target = take("train")
            block = i // (20 if phase != "dev" else 16)
            label = f"{phase}/{i}"
            table[phase].append(
                dict(
                    **source,
                    target=target["text"],
                    target_sha=target["sha256"],
                    target_uid=target["uid"],
                    target_caption=target["caption"],
                    phase=phase,
                    position=i,
                    key=f"{phase}-{block:02d}",
                    issue=number("issue/" + label) % 2**32,
                    seed=number("sample/" + label),
                )
            )
    paths = sorted((root / "val2017").glob("*.jpg"), key=lambda p: number("natural/" + p.name))
    prior = {r["file_sha256"] for r in prior_photos}
    it = iter(paths)
    for phase in NEGATIVE:
        table[phase] = []
        for i in range(1000):
            label = f"{phase}/{i}"
            if i < 500:
                for path in it:
                    uid = int(path.stem)
                    if uid in used["COCO"]:
                        continue
                    sha = hash_bytes(path.read_bytes())
                    if sha in prior:
                        continue
                    prior.add(sha)
                    used["COCO"].add(uid)
                    row = {"dataset": "natural", "file": path.name, "uid": uid, "sha256": sha}
                    break
                else:
                    raise ValueError("Insufficient new natural images")
            else:
                row = take("train")
            table[phase].append(
                dict(
                    **row,
                    phase=phase,
                    position=i,
                    key=f"neg-{i % 10:02d}",
                    seed=number("sample/" + label),
                )
            )
    audit(manifest(table))
    return table


def audit(table):
    if set(table) != set(SIZES) | set(NEGATIVE):
        raise ValueError("Unexpected panel")
    identities, texts, ids = set(), set(), set()

    def register(dataset, uid, sha):
        item = ("SDP" if dataset == "SDP" else "COCO", uid)
        if item in identities or sha in texts:
            raise ValueError("Repeated source or file")
        identities.add(item)
        texts.add(sha)

    for phase, n in {**SIZES, **dict.fromkeys(NEGATIVE, 1000)}.items():
        if len(table[phase]) != n:
            raise ValueError("Incomplete panel")
        for i, row in enumerate(table[phase]):
            if row["phase"] != phase or row["position"] != i:
                raise ValueError("Bad position")
            register(row["dataset"], row["uid"], row["sha256"])
            if phase in SIZES:
                if row["dataset"] != ("SDP" if i % 2 else "val"):
                    raise ValueError("Unbalanced prompt stratum")
                register("train", row["target_uid"], row["target_sha"])
                a = (row["key"], row["issue"])
                if a in ids:
                    raise ValueError("Repeated issue number")
                ids.add(a)
            elif (row["dataset"] == "natural") != (i < 500):
                raise ValueError("Invalid control group")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    from transformers import CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(
        os.environ["PILOTBIND_SD21"], subfolder="tokenizer", local_files_only=True
    )
    tab = build(
        Path(os.environ["PILOTBIND_NULL_IMAGES"]).parent,
        args.work / "assets/sdp_eval.parquet",
        lambda text: tokenizer.encode(text, verbose=False),
    )
    m = manifest(tab)
    write_locked(args.work / "prompts.json", tab)
    write_locked(args.work / "panel.json", m)
    print("counts", {k: len(v) for k, v in tab.items()})
    print("panel", hash_bytes((args.work / "panel.json").read_bytes()))


if __name__ == "__main__":
    main()
