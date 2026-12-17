"""Evaluate blind encoder restoration on archived development queries."""

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.sd21.idle import reserve
from experiments.sd21.protocol import trial_key
from pilotbind.carrier import latent_to_dct
from pilotbind.images import Assets, Backend
from pilotbind.recovery.optics import restore
from pilotbind.trajectory import STEPS

from .recover import save

VIEWS = {"soft": (1.55, 0.03), "mid": (2.50, 0.01), "strong": (2.8, 0.003), "gentle": (2.5, 0.08)}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--prefix", choices=["holdout", "confirm"], default="holdout")
    cli.add_argument("--kinds", nargs="+", default=["blur3", "median7"])
    cli.add_argument("--views", nargs="+", default=list(VIEWS))
    cli.add_argument("--missing", type=Path, help="Limit to batches with at least one missing header")
    args = cli.parse_args()
    start = time.monotonic()
    reserve()
    model = Backend(Assets.from_env(instance_only=True))
    for issue in sorted(args.root.glob(f"{args.prefix}-*/issue.npz")):
        d = issue.parent
        key = trial_key(d.name)
        ids = np.load(issue)["ids"]
        z = np.stack([latent_to_dct(x) for x in np.load(issue)["latent"]])
        for task in args.kinds:
            if args.missing:
                import json

                records = json.loads((args.missing / f"{d.name}.json").read_bytes())
                if not any(row["condition"] == task and row["index"] is None for row in records):
                    continue
            with np.load(d / f"{task}.npz") as record:
                imgs = [Image.fromarray(x) for x in record["images"]]
                hashes = record["query_hash"]
            for view in args.views:
                path = d / f"{task}-{view}.npz"
                if path.exists():
                    continue
                traces = model.invert([restore(im, *VIEWS[view]) for im in imgs])
                save(path, query_hash=hashes, traces=np.stack([[p[i] for i in STEPS] for p in traces]))
                end = np.stack([latent_to_dct(t[50]) for t in traces])
                results = [key.decode_blind(x)["index_hat"] == i for x, i in zip(end, ids, strict=True)]
                alignment = (np.sign(end[:, :8192]) == np.sign(z[:, :8192])).mean(axis=1)
                print(
                    d.name,
                    task,
                    view,
                    np.array(results).astype(int),
                    alignment.round(3),
                    round(time.monotonic() - start),
                )
    print("complete", round(time.monotonic() - start))


if __name__ == "__main__":
    main()
