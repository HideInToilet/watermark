"""Generate a blocked, paired evidence archive on an opted-in remote GPU."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np

from pilotbind.blind import Observation, Reader
from pilotbind.carrier import latent_to_dct
from pilotbind.channel import RADIUS, Sketch
from pilotbind.decision import Policy, decide
from pilotbind.images import Assets, Backend, image512

from .calibrate import fit
from .idle import reserve
from .protocol import (
    ARMS,
    BATCH,
    CHUNKS,
    GROUPS,
    N_NULL,
    NULL_HASH,
    REPROMPT,
    SOURCE_HASH,
    blocks,
    digest,
    hash_bytes,
    read_inputs,
    rng_for,
    source_index,
    source_table,
    transforms,
    trial_key,
)


def write_locked(path, obj, *, compressed=False):
    """Publish a complete file exactly once, without following an existing output."""
    raw = (
        json.dumps(
            obj, indent=None if compressed else 2, sort_keys=True, allow_nan=False, ensure_ascii=False
        )
        + "\n"
    ).encode()
    if compressed:
        raw = gzip.compress(raw, compresslevel=6, mtime=0)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    with tmp.open("xb") as file:
        file.write(raw)
        file.flush()
        os.fsync(file.fileno())
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def code_digest():
    source = Path(__file__).resolve().parents[2]
    files = [
        *sorted((source / "pilotbind").glob("*.py")),
        *(Path(__file__).with_name(s + ".py") for s in ("run", "calibrate", "idle", "protocol")),
    ]
    return digest(
        {
            str(f.relative_to(source).as_posix()): hash_bytes(f.read_bytes().replace(b"\r\n", b"\n"))
            for f in files
        }
    )


def metrics(before, after):
    a, b = map(latent_to_dct, (before, after))

    def cosine(x, y):
        return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))

    return {
        "energy": float((a - b) @ (a - b)),
        "global_cos": cosine(a, b),
        "low_cos": cosine(a[RADIUS < 24], b[RADIUS < 24]),
    }


def reference_cosines(first, query):
    """Oracle angles are evaluation labels stored outside the verifier interface."""
    return {k: float(np.sum(x * query[k], axis=-1).mean()) for k, x in first.items()}


def slices(ids):
    for a in range(0, len(ids), BATCH):
        yield ids[a : a + BATCH]


def acquire(ms, prompts, key, block, group, positions, arm, wrong_key, *, panel=None):
    """Pair raw prompt, signs and draft across the main method and its single-channel ablation."""
    single = arm == "instance"
    ids = [source_index(pos) for pos in positions]
    texts = [prompts[group][pos] for pos in positions]
    signs = [key.encode_signs(i, rng_for(f"{block}/{i}/signs"))[0] for i in ids]
    drafts = np.stack([Sketch(key.k_prng, i).draft(s) for i, s in zip(ids, signs)])
    images = ms.generate(texts, drafts)
    draft_hash = [hash_bytes(im.tobytes()) for im in images]
    first = ms.features(images, instance_only=single)
    marked = np.stack(
        [Sketch(key.k_prng, i).embed(s, f, instance_only=single) for i, s, f in zip(ids, signs, first)]
    )
    del images
    released = ms.generate(texts, marked)
    geometry = [metrics(a, b) for a, b in zip(drafts, marked)]
    # No label, expected index, draft, or true cosine is passed to Reader.
    queries = {}
    if panel is None:
        conditions, table = GROUPS[group], source_table()[group]
        offset = 0 if group == "test" else sum(CHUNKS["test"])
        replacement = {c: (c, "alternate", offset) for c in REPROMPT}
    else:
        conditions, table, replacement = panel
    for condition in conditions:
        if condition in replacement:
            model, cohort, offset = replacement[condition]
            if model not in REPROMPT:
                raise ValueError("Unknown Reprompt model")
            alternate = [prompts[cohort][offset + p] for p in positions]
            # Published Reprompt protocol, Müller et al., CVPR 2025, using the clean endpoint.
            endpoints = np.stack([path[50] for path in queries["clean"]["path"]])
            pictures = ms.generate(alternate, endpoints, transfer=(model == "reprompt_sd15"))
        elif condition == "regen06":
            pictures = ms.purify(released, regeneration=True)
        else:
            pictures = [
                transforms(im, condition, f"{block}/{i}/{condition}") for i, im in zip(ids, released)
            ]
        queries[condition] = {
            "path": ms.invert(pictures),
            "features": ms.features(pictures, instance_only=single),
            "purified": ms.sscd(ms.purify(pictures)),
            "digest": [hash_bytes(im.tobytes()) for im in pictures],
        }
    rows = []
    reader = Reader(key, instance_only=single, cache=True)
    for j, pos in enumerate(positions):
        for condition, q in queries.items():
            observation = reader.read(q["path"][j], q["features"][j], q["purified"][j])
            comparison = {"angles": reference_cosines(first[j], q["features"][j])}
            if condition == "clean":
                comparison.update(
                    geometry=geometry[j],
                    draft_hash=draft_hash[j],
                    wrong_key_sign=bool(
                        wrong_key.decode_blind(latent_to_dct(q["path"][j][50]))["detected"]
                    ),
                )
            rows.append(
                {
                    "group": group,
                    "block": block,
                    "arm": arm,
                    "position": pos,
                    "uid": table[pos]["uid"],
                    "condition": condition,
                    "query_hash": q["digest"][j],
                    "observation": observation.record(),
                    "audit": comparison,
                }
            )
    return rows


def natural(ms, output, policy):
    from PIL import Image

    manifest = Path(__file__).with_name("null.json")
    images = Path(os.environ["PILOTBIND_NULL_IMAGES"])
    data = manifest.read_bytes().replace(b"\r\n", b"\n")
    if hash_bytes(data) != NULL_HASH:
        raise ValueError("Unexpected natural-image cohort")
    entries = json.loads(data)
    if len(entries) != N_NULL or len({r["file_sha256"] for r in entries}) != N_NULL:
        raise ValueError("Invalid null sample")
    result = []
    key = trial_key("natural")
    reader = Reader(key)
    for batch in slices(entries):
        photos = []
        for item in batch:
            p = images / Path(item["file_name"]).name
            if hash_bytes(p.read_bytes()) != item["file_sha256"]:
                raise ValueError("Natural image hash mismatch")
            with Image.open(p) as im:
                photos.append(image512(im))
        for item, image, path in zip(batch, photos, ms.invert(photos)):
            if key.decode_blind(latent_to_dct(path[50]))["detected"]:
                obs = reader.read(path, ms.features([image])[0], ms.sscd(ms.purify([image]))[0])
            else:
                obs = Observation("no_sign")
            result.append(
                {
                    "id": item["null_idx"],
                    "file": item["file_sha256"],
                    "observation": obs.record(),
                    "verdict": decide(obs, policy).verdict,
                }
            )
        print("null", len(result), flush=True)
    write_locked(output / "natural.json.gz", result, compressed=True)


def load_block(path, pin):
    obj = json.loads(gzip.decompress(path.read_bytes()))
    if obj["code"] != pin or obj["sources"] != SOURCE_HASH or digest(obj["rows"]) != obj["data"]:
        raise ValueError("Checkpoint provenance changed")
    return obj["rows"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--phase", choices=("calibration", "test", "diagnostic", "natural", "all"), required=True
    )
    args = p.parse_args()
    os.umask(0o077)
    reserve()
    ms = None
    start = time.monotonic()
    pin = code_digest()
    prompts = read_inputs(args.panel)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.phase != "calibration" and args.phase != "all":
        for arm in ARMS:
            cal = [
                row
                for block, _ in blocks("calibration")
                for row in load_block(out / f"{block}-{arm}.json.gz", pin)
            ]
            if fit(cal, arm) != Policy.load(out / f"{arm}.json"):
                raise ValueError("Calibration is not frozen")
    for group in (*CHUNKS, "natural"):
        if args.phase not in (group, "all"):
            continue
        if group == "natural":
            if not (out / "natural.json.gz").exists():
                if ms is None:
                    ms = Backend(Assets.from_env())
                natural(ms, out, Policy.load(out / "main.json"))
            continue
        all_rows = {a: [] for a in ARMS}
        for block, idx in blocks(group):
            key = trial_key(block)
            wrong = trial_key(block + "/wrong")
            for arm in ARMS:
                dest = out / f"{block}-{arm}.json.gz"
                if dest.exists():
                    rows = load_block(dest, pin)
                else:
                    if ms is None:
                        ms = Backend(
                            Assets.from_env(transfer=args.phase not in ("calibration", "natural"))
                        )
                    rows = []
                    for pts in slices(idx):
                        rows.extend(acquire(ms, prompts, key, block, group, pts, arm, wrong))
                        print(
                            "complete",
                            block,
                            arm,
                            pts,
                            len(rows),
                            round(time.monotonic() - start),
                            flush=True,
                        )
                    write_locked(
                        dest,
                        {"sources": SOURCE_HASH, "code": pin, "data": digest(rows), "rows": rows},
                        compressed=True,
                    )
                all_rows[arm].extend(rows)
        if group == "calibration":
            for arm in ARMS:
                policy = fit(all_rows[arm], arm)
                path = out / f"{arm}.json"
                if not path.exists():
                    write_locked(path, policy.to_dict())
                if Policy.load(path) != policy:
                    raise ValueError("Calibration drift")
                print("sealed", arm, policy.pooled_min, policy.calibration_digest, flush=True)
    print("done", args.phase, pin, round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    main()
