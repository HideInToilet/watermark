"""COCO captions with their original photos, plus a text-only SDP sample.

The independent quality comparison is separate from detection, calibration,
and the paired comparison on the registered 500 sources.
"""

from __future__ import annotations

import argparse
import os
from functools import lru_cache
from pathlib import Path

from experiments.budget.protocol import CANDIDATE, EXTERNAL, arm, lock
from experiments.frontier.panels import (
    HUMAN,
    SDP_SHA,
    UNSUITABLE,
    coco,
    number,
    rows_by_priority,
    signature,
)
from experiments.frontier.suite import carrier_domain, load
from experiments.sd21.protocol import digest, hash_bytes

from .features import checksum, server, source_tag

PREFIX = "quality-rgb-20261218"
COCO = 4900
SDP = 1000
N = COCO + SDP
ISSUERS = ("unsigned", CANDIDATE, "tripwire_gspp", "gspp_s", "seal")
REPLICATES = (0, 1)
UNITS = [(i, min(i + 300, N)) for i in range(0, N, 300)]
DATA = "subjects.json.gz"
LOCK = "distribution.json"


def case(i, trial):
    if trial not in REPLICATES or i not in range(N):
        raise ValueError("Unknown replicate or prompt")
    root = f"{PREFIX}/draw/{trial}/{i}"
    return {
        "position": i,
        "seed": number(root + "/seed"),
        "issue": number(root + "/index") % (2**32),
        "key": i // 20,
    }


def domain(m):
    return carrier_domain("pilotbind" if m == CANDIDATE else m, "test")


def groupkey(m, trial, block):
    from experiments.frontier.panels import secret

    if m not in (*EXTERNAL, CANDIDATE) or trial not in REPLICATES or block not in range(N // 20):
        raise ValueError("Invalid key group")
    return secret(f"{PREFIX}/issuer/{trial}/{domain(m)}/{block}")


def public(r):
    return {k: v for k, v in r.items() if k != "text"}


def verify(rows):
    if len(rows) != N:
        raise ValueError("Incomplete quality panel")
    seen = set()
    prompts = set()
    for i, r in enumerate(rows):
        k = r["dataset"], r["uid"]
        text = r["text"]
        if (
            r["dataset"] != ("val" if i < COCO else "SDP")
            or k in seen
            or not 12 <= len(text) <= 360
            or UNSUITABLE.search(text)
            or signature(text) in prompts
            or (i >= COCO and HUMAN.search(text))
            or not 1 <= r["tokens"] <= 77
            or hash_bytes(text.encode()) != r["sha256"]
            or (i < COCO) != (len(r.get("photo", "")) == 64)
            or (i < COCO) != (r["caption"] is not None)
        ):
            raise ValueError("Duplicate, unpaired, ineligible or altered prompt")
        seen.add(k)
        prompts.add(signature(text))
    if len({s["photo"] for s in rows[:COCO]}) != COCO:
        raise ValueError("Duplicate COCO references")
    return rows


def inputs(work):
    import pyarrow.parquet as pq
    from transformers import CLIPTokenizer

    server()
    photos = Path(os.environ["PILOTBIND_NULL_IMAGES"])
    src = work.parent / "frontier/assets/sdp_eval.parquet"
    if checksum(src) != SDP_SHA:
        raise ValueError("Unexpected SDP data")
    groups = {
        "val": coco(photos.parent, "val"),
        "SDP": [
            {"dataset": "SDP", "uid": j, "caption": None, "text": s.strip()}
            for j, s in enumerate(pq.read_table(src)["Prompt"].to_pylist())
        ],
    }
    tokenizers = [
        CLIPTokenizer.from_pretrained(
            os.environ["PILOTBIND_SD21"], subfolder="tokenizer", local_files_only=True
        ),
        CLIPTokenizer.from_pretrained(work / "image_quality/assets/clip-g", local_files_only=True),
    ]
    ids = set()
    texts = set()
    seqs = [set() for _ in tokenizers]
    result = []
    for ds, n in (("val", COCO), ("SDP", SDP)):
        chosen = 0
        for r in rows_by_priority(groups[ds], f"{PREFIX}/{ds}"):
            k = ds, r["uid"]
            t = r["text"]
            if (
                k in ids
                or not 12 <= len(t) <= 360
                or UNSUITABLE.search(t)
                or (ds == "SDP" and HUMAN.search(t))
                or signature(t) in texts
            ):
                continue
            encoded = [tuple(c.encode(t, verbose=False)) for c in tokenizers]
            if any(len(a) > 77 or a in old for a, old in zip(encoded, seqs, strict=True)):
                continue
            for a, old in zip(encoded, seqs, strict=True):
                old.add(a)
            ids.add(k)
            texts.add(signature(t))
            r.update(tokens=max(map(len, encoded)), sha256=hash_bytes(t.encode()))
            if ds == "val":
                r["photo"] = checksum(photos / f"{r['uid']:012d}.jpg")
            result.append(r)
            chosen += 1
            if chosen == n:
                break
        if chosen != n:
            raise ValueError(f"Too few eligible {ds} captions, {chosen} for {n}")
    return verify(result)


@lru_cache(maxsize=1)
def specification():
    from . import draw

    allocation = [case(i, t) for t in REPLICATES for i in range(N)]
    if len({a["seed"] for a in allocation}) != len(allocation):
        raise ValueError("Repeated seeds")
    for t in REPLICATES:
        if len({(case(i, t)["key"], case(i, t)["issue"]) for i in range(N)}) != N:
            raise ValueError("Repeated issuer index within a key")
    return {
        "prefix": PREFIX,
        "replicates": list(REPLICATES),
        "primary_seed": 0,
        "counts": {"COCO": COCO, "SDP": SDP},
        "allocation": digest(allocation),
        "features": source_tag(),
        "issuer_signatures": {m: arm(m)[0] for m in (*EXTERNAL, CANDIDATE)},
        "programs": {
            p.name: hash_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
            for p in map(Path, [__file__, draw.__file__])
        },
        "methods": list(ISSUERS),
        "groups": [list(x) for x in UNITS],
        "draw": "SD 2.1 Base, 512x512, 50-step final DPM-Solver, CFG 7.5. Single release per prompt and method.",
        "fid": "TF-compatible Inception pool3 against the paired original val2017 photos, uint8, original resolution. Full-sample polynomial KID as a supplementary statistic.",
        "clip": "LAION OpenCLIP ViT-g/14 s12B b42K, one unscaled cosine per caption-image pair. COCO and SDP reported separately.",
        "report": "Each seed reported separately. Do not pool images across seeds. Prompt IDs may overlap other studies. The selection uses no image scores.",
    }


def plan(rows):
    return {**specification(), "subjects": digest(list(map(public, verify(rows))))}


def read(work):
    root = work / "image_quality"
    rows = load(root / DATA)
    p = plan(rows)
    if p != load(root / LOCK):
        raise ValueError("Changed quality protocol or inputs")
    return rows, digest(p)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    server()
    root = args.work / "image_quality"
    if not args.verify:
        rows = inputs(args.work)
        lock(root / DATA, rows)
        lock(root / LOCK, plan(rows))
    rows, tag = read(args.work)
    print("quality design", tag, len(rows), COCO, SDP, flush=True)


if __name__ == "__main__":
    main()
