"""One fixed policy, new prompts, independent keys, and a natural-photo control."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from pathlib import Path

from experiments.sd21.archive import HOME, calibration, equivalent, require
from experiments.sd21.idle import reserve
from experiments.sd21.prepare import prepare
from experiments.sd21.protocol import digest, hash_bytes, trial_key
from experiments.sd21.run import acquire, slices, write_locked
from pilotbind.blind import Observation, Reader
from pilotbind.carrier import latent_to_dct
from pilotbind.decision import Policy
from pilotbind.images import Assets, Backend, image512

from .panels import HOLDOUT_HASH, N_PHOTO, PHOTO_HASH, holdout_blocks, holdout_table, photos
from .run import CONDITIONS, REPLACEMENT, fingerprint
from .selection import profiles, select


def deployed():
    selection = HOME / "evidence" / "selection"
    report = json.loads((selection / "summary.json").read_bytes())
    profile = select(report["profiles"])
    require(profile is not None and profile == report["chosen"], "No confirmed operating point")
    expected = profiles(calibration()[0])[profile]
    policy = Policy.load(HOME / "pilotbind" / "policy.json")
    equivalent(policy, expected)
    equivalent(policy, Policy.load(selection / "policy.json"))
    return profile, policy


def code_pin(policy):
    return digest(
        {
            "run": fingerprint(),
            "policy": digest(policy.to_dict()),
            "module": hash_bytes(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
            "panels": hash_bytes(
                Path(__file__).with_name("panels.py").read_bytes().replace(b"\r\n", b"\n")
            ),
        }
    )


def natural_blocks():
    rows = photos()
    for i in range(N_PHOTO // 100):
        yield f"holdout-natural-{i:02d}", rows[100 * i : 100 * (i + 1)]


def read_sealed(path, pin, sha, block, profile):
    obj = json.loads(gzip.decompress(path.read_bytes()))
    require(
        obj["code"] == pin
        and obj["source"] == sha
        and obj["block"] == block
        and obj["profile"] == profile
        and digest(obj["rows"]) == obj["data"],
        "Inconsistent final receipt",
    )
    return obj["rows"]


def natural(backend, entries, block, policy, img_dir):
    from PIL import Image

    key = trial_key(block)
    reader = Reader(key, instance_only=policy.instance_only)
    result = []
    for batch in slices(entries):
        images = []
        for entry in batch:
            f = img_dir / entry["file_name"]
            require(hash_bytes(f.read_bytes()) == entry["file_sha256"], "Unexpected photo")
            with Image.open(f) as photo:
                images.append(image512(photo))
        paths = backend.invert(images)
        for entry, image, path in zip(batch, images, paths, strict=True):
            obs = Observation("no_sign")
            if key.decode_blind(latent_to_dct(path[50]))["detected"]:
                features = backend.features([image], instance_only=policy.instance_only)[0]
                cleaned = backend.sscd(backend.purify([image]))[0]
                obs = reader.read(path, features, cleaned)
            result.append(
                {
                    "position": entry["position"],
                    "file": entry["file_sha256"],
                    "observation": obs.record(),
                }
            )
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--captions", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--check-inputs", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    profile, policy = deployed()
    arm = "instance" if policy.instance_only else "main"
    groups = holdout_table()
    spec = prepare(json.loads(args.captions.read_bytes())["annotations"], {}, groups)
    prompts = {k: [r["prompt"] for r in rows] for k, rows in spec.items()}
    img_dir = Path(os.environ["PILOTBIND_NULL_IMAGES"])
    for entry in photos():
        require(
            hash_bytes((img_dir / entry["file_name"]).read_bytes()) == entry["file_sha256"],
            "Photo preflight failed",
        )
    pin = code_pin(policy)
    print("profile", profile, "pin", pin, flush=True)
    if args.check_inputs:
        return
    reserve()
    args.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    model = None
    for is_photo, items in ((False, holdout_blocks()), (True, natural_blocks())):
        sha = PHOTO_HASH if is_photo else HOLDOUT_HASH
        for block, batch in items:
            f = args.out / f"{block}.json.gz"
            if not f.exists():
                if model is None:
                    model = Backend(
                        Assets.from_env(transfer=not is_photo, instance_only=policy.instance_only)
                    )
                if is_photo:
                    rows = natural(model, batch, block, policy, img_dir)
                else:
                    rows = acquire(
                        model,
                        prompts,
                        trial_key(block),
                        block,
                        "sources",
                        batch,
                        arm,
                        trial_key(block + "/wrong"),
                        panel=(CONDITIONS, groups["sources"], REPLACEMENT),
                    )
                record = {
                    "block": block,
                    "code": pin,
                    "profile": profile,
                    "source": sha,
                    "data": digest(rows),
                    "rows": rows,
                }
                write_locked(f, record, compressed=True)
            rows = read_sealed(f, pin, sha, block, profile)
            expected = len(batch) if is_photo else len(batch) * len(CONDITIONS)
            require(len(rows) == expected, "Incomplete holdout")
            print("complete", block, len(rows), round(time.monotonic() - start), flush=True)
    print("finished", profile, pin, round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    main()
