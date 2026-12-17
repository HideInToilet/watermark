"""Development-only, paired prompt evaluation of carrier and issuer updates."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.confirm.panels import holdout_blocks, holdout_table
from experiments.confirm.run import blocks, table
from experiments.sd21.idle import reserve
from experiments.sd21.prepare import prepare
from experiments.sd21.protocol import (
    hash_bytes,
    rng_for,
    source_index,
    transforms,
    trial_key,
    trial_seed,
)
from experiments.sd21.run import write_locked
from pilotbind.blind import Reader
from pilotbind.decision import Policy, decide
from pilotbind.images import Assets, Backend
from pilotbind.recovery.compact import CompactTrellis
from pilotbind.recovery.issuance import release
from pilotbind.recovery.trellis import SignTrellis
from pilotbind.recovery.verified import issue as equilibrium_issue
from pilotbind.trajectory import STEPS

from .recover import TASKS, save

ROOT = Path(__file__).resolve().parents[2]


def dev_key(block, arm):
    if arm == "compact":
        return CompactTrellis(trial_seed(f"recovery/key/{block}"))
    if arm == "trellis":
        return SignTrellis(trial_seed(f"recovery/key/{block}"))
    if arm == "original":
        return trial_key(block)
    raise ValueError("Unsupported carrier")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--captions", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--updates", type=int, default=1)
    cli.add_argument("--equilibrium", action="store_true")
    cli.add_argument("--arm", choices=["trellis", "original", "compact"], default="trellis")
    cli.add_argument("--panels", nargs="+", choices=["holdout", "selection"], default=["holdout"])
    cli.add_argument("--extra", action="store_true")
    args = cli.parse_args()
    start = time.monotonic()
    annotations = json.loads(args.captions.read_bytes())["annotations"]
    policy = Policy.load(ROOT / "pilotbind/policy.json")
    reserve()
    model = Backend(Assets.from_env(transfer=True))
    args.out.mkdir(exist_ok=True, parents=True)
    conditions = [*TASKS, "reprompt_sd21", "reprompt_sd15"]
    if args.extra:
        conditions += ["jpeg25", "noise005", "bright2", "erasing25", "regen06"]
    counts = Counter()
    for panel in args.panels:
        old = panel == "holdout"
        groups = holdout_table() if old else table()
        prompts = prepare(annotations, {}, groups)
        for block, positions in holdout_blocks() if old else blocks():
            d = args.out / block
            d.mkdir(exist_ok=True)
            dest = d / "rows.json"
            if not dest.exists():
                key = dev_key(block, args.arm)
                ids = [source_index(p) for p in positions]
                texts = [prompts["sources"][p]["prompt"] for p in positions]
                alternate = [prompts["alternate0"][p]["prompt"] for p in positions]
                rngs = [rng_for(f"{block}/{i}/signs") for i in ids]
                if args.equilibrium:
                    if args.updates != 4 or args.arm != "trellis":
                        raise ValueError("Use the four-update trellis configuration")
                    images = equilibrium_issue(model, key, texts, ids, rngs)
                else:
                    images = release(model, key, texts, ids, rngs, updates=args.updates)
                rows = []
                endpoints = None
                for task in conditions:
                    if task.startswith("reprompt_"):
                        batch = model.generate(alternate, endpoints, transfer=task.endswith("15"))
                    elif task == "regen06":
                        batch = model.purify(images, regeneration=True)
                    else:
                        batch = [
                            transforms(image, task, f"{block}/{i}/{task}")
                            for i, image in zip(ids, images, strict=True)
                        ]
                    hashes = [hash_bytes(im.tobytes()) for im in batch]
                    traces = model.invert(batch)
                    if task == "clean":
                        endpoints = np.stack([path[50] for path in traces])
                    features = model.features(batch)
                    purified = model.sscd(model.purify(batch))
                    save(
                        d / (task + ".npz"),
                        query_hash=hashes,
                        images=np.stack([np.asarray(im) for im in batch]),
                        traces=np.stack([[path[t] for t in STEPS] for path in traces]),
                        purified=purified,
                        **{name: np.stack([f[name] for f in features]) for name in features[0]},
                    )
                    reader = Reader(key)
                    for j, pos in enumerate(positions):
                        obs = reader.read(traces[j], features[j], purified[j])
                        decision = decide(obs, policy)
                        rows.append(
                            {
                                "arm": args.arm,
                                "updates": args.updates,
                                "equilibrium": args.equilibrium,
                                "block": block,
                                "position": pos,
                                "uid": groups["sources"][pos]["uid"],
                                "task": task,
                                "hash": hashes[j],
                                "expected": ids[j],
                                "observation": obs.record(),
                                "verdict": decision.verdict,
                                "reason": decision.reason,
                            }
                        )
                    print(
                        block,
                        task,
                        "".join(
                            r["verdict"][0] if r["verdict"] != "Unwatermarked" else "N"
                            for r in rows[-len(images) :]
                        ),
                        round(time.monotonic() - start),
                    )
                write_locked(dest, rows)
            rows = json.loads(dest.read_bytes())
            assert len(rows) == len(conditions) * len(positions)
            assert all(r["updates"] == args.updates and r["arm"] == args.arm for r in rows)
            assert all(r.get("equilibrium", False) == args.equilibrium for r in rows)
            counts.update((r["task"], r["verdict"]) for r in rows)
    print("complete", round(time.monotonic() - start), counts)


if __name__ == "__main__":
    main()
