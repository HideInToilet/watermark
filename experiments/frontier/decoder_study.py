"""Matched decoder-inversion ablation on the prior filtered development images."""

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.sd21.idle import reserve
from experiments.sd21.protocol import trial_key
from pilotbind.carrier import latent_to_dct
from pilotbind.images import Assets, Backend
from pilotbind.recovery.inversion import Inverter
from pilotbind.trajectory import STEPS

from .recover import save


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--stops", nargs="+", type=int, default=[10, 30, 100])
    cli.add_argument("--blocks", nargs="+", type=int, default=list(range(8)))
    cli.add_argument("--prefix", choices=["holdout", "confirm"], default="holdout")
    cli.add_argument("--conditions", nargs="+", default=["blur3", "median7"])
    cli.add_argument("--batch", type=int, default=2)
    args = cli.parse_args()
    start = time.monotonic()
    reserve()
    backend = Backend(Assets.from_env(instance_only=True))
    inv = Inverter(backend)
    for i in args.blocks:
        d = args.root / f"{args.prefix}-{i:02d}"
        key = trial_key(d.name)
        ids = np.load(d / "issue.npz")["ids"]
        z = np.stack([latent_to_dct(x) for x in np.load(d / "issue.npz")["latent"]])
        for condition in args.conditions:
            with np.load(d / f"{condition}.npz") as m:
                imgs = [Image.fromarray(x) for x in m["images"]]
                hashes = m["query_hash"]
            paths = {s: d / f"{condition}-vae{s}.npz" for s in args.stops}
            groups = {s: [] for s, path in paths.items() if not path.exists()}
            if not groups:
                continue
            for j in range(0, len(imgs), args.batch):
                for s, latent in inv.latent_sequence(imgs[j : j + args.batch], groups.keys()):
                    groups[s].extend([list(t.values()) for t in inv.trajectory(latent)])
            for s, rows in groups.items():
                traces = np.stack(rows)
                assert traces.shape == (len(ids), len(STEPS), 4, 64, 64)
                save(paths[s], query_hash=hashes, traces=traces)
                v = np.stack([latent_to_dct(t[-1]) for t in traces])
                results = [key.decode_blind(x)["index_hat"] == i for x, i in zip(v, ids, strict=True)]
                alignment = (np.sign(v[:, :8192]) == np.sign(z[:, :8192])).mean(axis=1)
                print(
                    d.name,
                    condition,
                    s,
                    np.array(results).astype(int),
                    alignment.round(3),
                    round(time.monotonic() - start),
                )
    print("complete", round(time.monotonic() - start))


if __name__ == "__main__":
    main()
