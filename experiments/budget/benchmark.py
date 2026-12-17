"""Same-device cost check, reversing the order of the arms halfway through."""

from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

from experiments.frontier.controls import pixel_digest
from experiments.frontier.inputs import prompts
from experiments.frontier.suite import load, save_once
from experiments.sd21.protocol import digest
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend

from .calibrated import system_for
from .engine import master, ready, runtime_id, timed
from .panel import read
from .protocol import ARMS, CANDIDATE, EXTERNAL, arm, lock

ORDER = ("tripwire_gspp", "pilotbind", "gspp_s", "pilotbind_lite", "seal", "pilotbind_2p")


def ordering(primary):
    if len(ORDER) != len(ARMS) or set(ORDER) != set(ARMS):
        raise ValueError("Invalid timing sequence")
    if not primary:
        return ORDER
    return tuple(m for m in ORDER if m in (*EXTERNAL, CANDIDATE))


def directory(work, batch, primary):
    return work / ("benchmark_primary" if primary else "benchmark") / str(batch)


def measure(system, rows):
    b = system.backend
    keys = [master(system.method, r) for r in rows]
    cuda = b.torch.cuda
    cuda.reset_peak_memory_stats()
    start = cuda.memory_allocated()
    images, draw = timed(b, system.generate, rows, keys)
    issued = cuda.max_memory_allocated()
    cuda.reset_peak_memory_stats()
    _, verify = timed(b, system.read, images, keys)
    checked = cuda.max_memory_allocated()
    return {
        "first": rows[0]["position"],
        "n": len(rows),
        "query": pixel_digest(images),
        "issue": draw,
        "verify": verify,
        "resident_bytes": start,
        "issue_peak": issued,
        "verify_peak": checked,
    }


def one(method, stamp, variant, rows, warm, batch):
    start = time.perf_counter()
    b = LiteBackend(Assets.from_env(instance_only=method == "seal"))
    system = system_for(method, b, variant)
    b.torch.cuda.synchronize()
    loaded = time.perf_counter() - start
    warm_cost = measure(system, warm)
    times = []
    for off in range(0, len(rows), batch):
        times.append(measure(system, rows[off : off + batch]))
    record = {
        "stamp": stamp,
        "method": method,
        "device": runtime_id(),
        "batch_size": batch,
        "loaded": loaded,
        "warmup": warm_cost,
        "observations": times,
    }
    return {**record, "digest": digest(record)}


def check(record, method, stamp, first, n, batch, device):
    if (
        record["method"] != method
        or record["stamp"] != stamp
        or record["device"]["gpu"] != device
        or record["batch_size"] != batch
        or digest({k: v for k, v in record.items() if k != "digest"}) != record["digest"]
    ):
        raise ValueError("Mismatch in timing conditions")
    data = record["observations"]
    if [v["first"] for v in data] != list(range(first, first + n, batch)):
        raise ValueError("Incomplete workload")
    if any(
        v["n"] != batch
        or len(v["query"]) != batch
        or min(v["issue"], v["verify"], v["resident_bytes"]) <= 0
        or min(v["issue_peak"], v["verify_peak"]) < v["resident_bytes"]
        for v in data
    ):
        raise ValueError("Bad memory or timing observation")
    return data


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("--batch", type=int, choices=(1, 4), default=4)
    cli.add_argument("--wait", type=int, default=0)
    cli.add_argument("--primary", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    sequence = ordering(args.primary)
    methods = {m: arm(m) for m in sequence}
    tune = read(args.work, "tune")
    sample = prompts(args.work.parent / "frontier", "dev")
    n = 40 if args.batch == 4 else 10
    folder = directory(args.work, args.batch, args.primary)
    ready(args.wait)
    import torch

    device = runtime_id()["gpu"]
    lock(
        folder / "card.json",
        {
            "uuid": device,
            "model": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "batch": args.batch,
        },
    )
    for k, order in enumerate((sequence, sequence[::-1])):
        a = k * 40
        group = tune[a : a + n]
        warm = sample[k * 4 : k * 4 + args.batch]
        for m in order:
            stamp, variant = methods[m]
            f = folder / f"{m}-{k}.json"
            if not f.exists():
                data = one(m, stamp, variant, group, warm, args.batch)
                check(data, m, stamp, a, n, args.batch, device)
                save_once(f, data)
                gc.collect()
                torch.cuda.empty_cache()
            obs = check(load(f), m, stamp, a, n, args.batch, device)
            print(
                "timed",
                m,
                k,
                "batch",
                args.batch,
                *(round(sum(v[c] for v in obs) / n, 4) for c in ("issue", "verify")),
            )
    print("complete", 2 * n, "images per issuer", device)


if __name__ == "__main__":
    main()
