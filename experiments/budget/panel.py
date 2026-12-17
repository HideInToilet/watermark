"""Fresh blocked prompts for the cost comparison, disjoint from all earlier panels."""

from __future__ import annotations

import argparse
import os
from functools import lru_cache
from pathlib import Path

from experiments.frontier import eigen_inputs, expanded
from experiments.frontier.inputs import panel, prompts
from experiments.frontier.panels import (
    HUMAN,
    ROOT,
    SCENE,
    SDP_SHA,
    UNSUITABLE,
    coco,
    manifest,
    number,
    rows_by_priority,
    secret,
    signature,
)
from experiments.frontier.suite import load, save_once
from experiments.sd21.protocol import digest, hash_bytes

PUBLIC = Path(__file__).with_name("panel.json.gz")
PREFIX = "budget/1/"
COUNTS = {"tune": 80, "test": 500, "negative": 1000}
PHASE = {"tune": "cal", "test": "test", "negative": "null_test"}


def issuer(domain, row, *, wrong=False):
    """Reserve four fresh development keys and 25 confirmation keys in each family."""
    phase = row["phase"]
    if phase not in PHASE.values():
        raise ValueError("Unexpected issuer split")
    if phase == "null_test" and wrong:
        raise ValueError("No wrong key on controls")
    label = "tune" if phase == "cal" else "test"
    limit = COUNTS[label] // 20
    block = row["position"] % limit if phase == "null_test" else row["position"] // 20
    if not 0 <= block < limit or row["key"] != f"budget-{label}-{block:02d}":
        raise ValueError("Invalid key block")
    return secret(f"{PREFIX}issuer/{domain}/{label}-{(block + int(wrong)) % limit:02d}")


def metadata(part, position):
    tag = f"{PREFIX}{part}/{position}"
    item = {"phase": PHASE[part], "position": position, "seed": number("sample/" + tag)}
    if part == "negative":
        return {**item, "key": f"budget-test-{position % 25:02d}"}
    return {
        **item,
        "key": f"budget-{part}-{position // 20:02d}",
        "issue": number("issue/" + tag) % 2**32,
    }


def previous():
    return {**panel(), "test": expanded.entire()}, eigen_inputs.verify(load(eigen_inputs.PUBLIC))


def verify(table):
    if set(table) != set(COUNTS) or manifest(table) != table:
        raise ValueError("Unexpected panel or private fields")
    ids, seen, keys, seeds = expanded.register(*previous())
    for f in ("sd21/null.json", "confirm/natural900.json"):
        seen.update(r["file_sha256"] for r in load(ROOT.parent / f))

    def register(source, uid, sha):
        if (
            type(uid) is not int
            or uid in ids[source]
            or sha in seen
            or len(sha) != 64
            or any(ch not in "0123456789abcdef" for ch in sha)
        ):
            raise ValueError("Duplicate or invalid item")
        ids[source].add(uid)
        seen.add(sha)

    for part, count in COUNTS.items():
        if len(table[part]) != count:
            raise ValueError("Incomplete panel")
        for i, r in enumerate(table[part]):
            if any(r[k] != v for k, v in metadata(part, i).items()) or r["seed"] in seeds:
                raise ValueError("Invalid seed or position")
            seeds.add(r["seed"])
            issuer("pilotbind", r)
            if part == "negative":
                source = "natural" if i < 500 else "train"
                if "issue" in r or "target_sha" in r:
                    raise ValueError("Unexpected control signature")
            else:
                source = "SDP" if i % 2 else "val"
                key = r["key"], r["issue"]
                if key in keys or not 1 <= r["target_tokens"] <= 77:
                    raise ValueError("Repeated issue number or incompatible target length")
                keys.add(key)
                register("train", r["target_uid"], r["target_sha"])
            if r["dataset"] != source:
                raise ValueError("Unexpected stratum")
            if source == "natural":
                if r["file"] != f"{r['uid']:012d}.jpg":
                    raise ValueError("Unexpected reference photo")
                source = "val"
            elif not 1 <= r["tokens"] <= 77:
                raise ValueError("Incompatible prompt length")
            register(source, r["uid"], r["sha256"])
    return table


def draw(work):
    import pyarrow.parquet as pq
    from transformers import CLIPTokenizer

    encoders = [
        CLIPTokenizer.from_pretrained(
            os.environ["PILOTBIND_SD21"], subfolder="tokenizer", local_files_only=True
        ),
        CLIPTokenizer.from_pretrained(os.environ["PILOTBIND_CLIP"], local_files_only=True),
    ]

    def encode(text):
        return [tuple(codec.encode(text, verbose=False)) for codec in encoders]

    records = {k: prompts(work, k) for k in panel()}
    records["test"] = expanded.expanded_prompts(work)
    fitting = eigen_inputs.read(work)
    if (manifest(records), manifest(fitting)) != previous():
        raise ValueError("Inconsistent historical panels")
    ids, seen, _, _ = expanded.register(records, fitting)
    for f in ("sd21/null.json", "confirm/natural900.json"):
        seen.update(r["file_sha256"] for r in load(ROOT.parent / f))
    encoded = [set() for _ in encoders]
    norm = set()

    def block(t):
        if signature(t) in norm:
            return
        norm.add(signature(t))
        for used, token in zip(encoded, encode(t), strict=True):
            used.add(token)

    for group in (*records.values(), *fitting.values()):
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
    photos = Path(os.environ["PILOTBIND_NULL_IMAGES"])
    val, train = coco(photos.parent, "val"), coco(photos.parent, "train")
    for group in (val, train, sdp):
        for r in group:
            if r["uid"] in ids[r["dataset"]]:
                block(r["text"])
    pools = {
        group: iter(rows_by_priority(rows, PREFIX + group))
        for group, rows in (("val", val), ("train", train), ("SDP", sdp))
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
            seqs = encode(t)
            if any(len(s) > 77 or s in used for s, used in zip(seqs, encoded, strict=True)):
                continue
            norm.add(signature(t))
            for s, used in zip(seqs, encoded, strict=True):
                used.add(s)
            ids[group].add(row["uid"])
            seen.add(sha)
            return {**row, "sha256": sha, "tokens": max(map(len, seqs))}
        raise ValueError(f"Too few disjoint prompts from {group}")

    table = {part: [] for part in COUNTS}
    for part in ("tune", "test"):
        for i in range(COUNTS[part]):
            r = take("SDP" if i % 2 else "val")
            t = take("train")
            table[part].append(
                {
                    **r,
                    **metadata(part, i),
                    "target": t["text"],
                    "target_uid": t["uid"],
                    "target_sha": t["sha256"],
                    "target_caption": t["caption"],
                    "target_tokens": t["tokens"],
                }
            )
    paths = iter(sorted(photos.glob("*.jpg"), key=lambda f: number(PREFIX + "natural/" + f.name)))
    for i in range(COUNTS["negative"]):
        if i < 500:
            for path in paths:
                uid = int(path.stem)
                if uid in ids["val"]:
                    continue
                sha = hash_bytes(path.read_bytes())
                if sha in seen:
                    continue
                seen.add(sha)
                ids["val"].add(uid)
                item = {"dataset": "natural", "file": path.name, "uid": uid, "sha256": sha}
                break
            else:
                raise ValueError("Too few unused natural controls")
        else:
            item = take("train")
        table["negative"].append({**item, **metadata("negative", i)})
    return table


@lru_cache(maxsize=1)
def public():
    record = load(PUBLIC)
    if digest(record["table"]) != record["digest"]:
        raise ValueError("Changed budget panel")
    return verify(record["table"])


def read(directory, part):
    table = load(directory / "prompts.json")
    if manifest(table) != public():
        raise ValueError("Unexpected prompts")
    for row in table[part]:
        if ("text" in row) != (row["dataset"] != "natural") or ("target" in row) != (
            part != "negative"
        ):
            raise ValueError("Unexpected private field")
        for field, sha in (("text", "sha256"), ("target", "target_sha")):
            if field in row and hash_bytes(row[field].encode()) != row[sha]:
                raise ValueError("Changed text")
    return table[part]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    table = draw(args.work.parent / "frontier")
    m = verify(manifest(table))
    if PUBLIC.exists() and public() != m:
        raise ValueError("Changed sampling order")
    save_once(args.work / "prompts.json", table)
    save_once(args.work / "panel.json.gz", {"digest": digest(m), "table": m})
    print("complete", COUNTS, digest(m))


if __name__ == "__main__":
    main()
