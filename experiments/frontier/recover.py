"""Recreate earlier development queries and cache traces for decoder diagnosis on the GPU host."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np

from experiments.confirm.panels import holdout_blocks, holdout_table
from experiments.confirm.run import blocks, table
from experiments.sd21.idle import reserve
from experiments.sd21.prepare import prepare
from experiments.sd21.protocol import hash_bytes, rng_for, source_index, transforms, trial_key
from pilotbind.channel import Sketch
from pilotbind.images import Assets, Backend
from pilotbind.trajectory import STEPS

ROOT = Path(__file__).resolve().parents[2]
TASKS = ("clean", "blur3", "median7", "jpeg70", "noise001", "resize05")


def issue(model, texts, key, ids, labels):
    signs = [key.encode_signs(i, rng_for(label))[0] for i, label in zip(ids, labels, strict=True)]
    sketches = [Sketch(key.k_prng, i) for i in ids]
    draft = np.stack([s.draft(b) for s, b in zip(sketches, signs, strict=True)])
    initial = model.generate(texts, draft)
    features = model.features(initial)
    z = np.stack([s.embed(b, f) for s, b, f in zip(sketches, signs, features, strict=True)])
    return model.generate(texts, z), z


def save(path, **items):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez(stream, **items)
    tmp.replace(path)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--captions", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--panels", nargs="+", choices=["holdout", "selection"], default=["holdout"])
    args = cli.parse_args()
    os.umask(0o077)
    start = time.monotonic()
    annotations = json.loads(args.captions.read_bytes())["annotations"]
    reserve()
    model = Backend(Assets.from_env())
    args.out.mkdir(exist_ok=True, parents=True)
    for panel in args.panels:
        old = panel == "holdout"
        groups = holdout_table() if old else table()
        prompts = prepare(annotations, {}, groups)["sources"]
        for block, positions in holdout_blocks() if old else blocks():
            directory = args.out / block
            directory.mkdir(exist_ok=True)
            if all((directory / (task + ".npz")).exists() for task in TASKS):
                continue
            archive = ROOT / "evidence" / panel / "blocks"
            fname = block + (".json.gz" if old else "-main.json.gz")
            records = json.loads(gzip.decompress((archive / fname).read_bytes()))["rows"]
            expected = {(r["position"], r["condition"]): r["query_hash"] for r in records}
            key = trial_key(block)
            ids = [source_index(p) for p in positions]
            texts = [prompts[p]["prompt"] for p in positions]
            images, latents = issue(model, texts, key, ids, [f"{block}/{i}/signs" for i in ids])
            save(directory / "issue.npz", latent=latents, ids=np.array(ids))
            for task in TASKS:
                path = directory / (task + ".npz")
                if path.exists():
                    continue
                batch = [
                    transforms(image, task, f"{block}/{i}/{task}")
                    for i, image in zip(ids, images, strict=True)
                ]
                hashes = [hash_bytes(im.tobytes()) for im in batch]
                matched = sum(h == expected[p, task] for h, p in zip(hashes, positions, strict=True))
                traces = model.invert(batch)
                features = model.features(batch)
                save(
                    path,
                    query_hash=hashes,
                    matches=matched,
                    images=np.stack([np.asarray(im) for im in batch]),
                    traces=np.stack([[path[t] for t in STEPS] for path in traces]),
                    purified=model.sscd(model.purify(batch)),
                    **{name: np.stack([f[name] for f in features]) for name in features[0]},
                )
                print(block, task, "pixel_matches", matched, "seconds", round(time.monotonic() - start))
    print("complete", round(time.monotonic() - start))


if __name__ == "__main__":
    main()
