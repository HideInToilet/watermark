"""Recover the frozen prompt panel from MS COCO annotations and two archival prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .protocol import N_NULL, NULL_HASH, ROOT, hash_bytes, read_inputs, source_table


def prepare(captions, extras, table):
    wanted = {
        (r["uid"], r["caption"]) for group in table.values() for r in group if r["caption"] is not None
    }
    by_id = {}
    for entry in captions:
        key = entry["image_id"], entry["id"]
        if key in wanted:
            if key in by_id:
                raise ValueError("Repeated COCO caption")
            by_id[key] = entry["caption"].strip()
    if set(by_id) != wanted:
        raise ValueError("Supply the MS COCO captions_train2017.json annotations")
    result = {}
    for group, records in table.items():
        result[group] = []
        for r in records:
            uid, cap = r["uid"], r["caption"]
            text = by_id[uid, cap] if cap is not None else extras[str(uid)].strip()
            if hash_bytes(text.encode()) != r["sha256"]:
                raise ValueError(f"Caption digest changed for {uid}")
            result[group].append(
                {
                    "uid": uid,
                    "dataset": r["dataset"],
                    "caption_id": cap,
                    "prompt": text,
                    "split": "train2017" if cap is not None else "archived",
                }
            )
    return result


def verify_null(images):
    raw = (ROOT / "null.json").read_bytes().replace(b"\r\n", b"\n")
    if hash_bytes(raw) != NULL_HASH:
        raise ValueError("Unexpected natural-image manifest")
    records = json.loads(raw)
    if len(records) != N_NULL or len({v["file_sha256"] for v in records}) != N_NULL:
        raise ValueError("Repeated natural image")
    for v in records:
        f = images / Path(v["file_name"]).name
        if hash_bytes(f.read_bytes()) != v["file_sha256"]:
            raise ValueError(f"COCO val2017 photo changed: {f.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--photos", type=Path, help="MS COCO val2017 directory to preflight")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.photos:
        verify_null(args.photos)
    panel = prepare(
        json.loads(args.captions.read_bytes())["annotations"],
        json.loads((ROOT / "historical.json").read_bytes()),
        source_table(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(panel, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print({k: len(v) for k, v in read_inputs(args.out).items()})


if __name__ == "__main__":
    main()
