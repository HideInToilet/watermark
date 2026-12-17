"""One paired batch. The public rewrite sees the same 50-step SD 2.1 endpoint in every arm."""

from __future__ import annotations

import hmac
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np

from experiments.frontier.controls import pixel_digest
from experiments.frontier.run import cache, digests, query
from experiments.frontier.suite import (
    QUERY,
    carrier_domain,
    family,
    issuer_key,
    load,
    save_once,
)
from experiments.sd21.idle import reserve
from experiments.sd21.protocol import digest, hash_bytes
from pilotbind.lite.codec import Reader, Recipe, decision, issue

BASES = ("pilotbind", "pilotbind_2p", "gspp_s", "tripwire_gspp", "seal")
CONDITIONS = (*QUERY, "wrong_key")


@dataclass(frozen=True)
class Variant:
    recipe: Recipe
    steps: int
    guard: bool = True
    accept: float = 0.57


def ready(wait):
    """Acquire only one authorized, fully idle GPU for this single invocation."""
    if not wait:
        reserve()
        return
    if sys.platform != "linux" or os.environ.get("PILOTBIND_REMOTE") != "1":
        raise RuntimeError("GPU execution is restricted to the research host")
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not device.startswith("GPU-") or "," in device or not 0 < wait <= 21600:
        raise ValueError("Select exactly one GPU and a bounded wait")
    import torch

    until = time.monotonic() + wait
    print("waiting for an idle device", device, flush=True)
    while True:
        try:
            reserve()
            break
        except RuntimeError as e:
            if "GPU is in use" not in str(e) or time.monotonic() >= until:
                raise
        time.sleep(1.5)
    torch.empty(1, device="cuda")
    pids = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    if set(pids.split()) != {str(os.getpid())}:
        raise RuntimeError("Unexpected concurrent use, releasing the device")
    print("device acquired", device, flush=True)


def master(method, row, wrong=False):
    base = method if method in BASES else "pilotbind"
    if row["phase"] in ("dev", "null_cal"):
        return issuer_key(base, row, wrong=wrong)
    from .panel import issuer

    return issuer(carrier_domain(base, "test"), row, wrong=wrong)


def reference_seeds(key, seeds):
    return [
        np.random.default_rng(
            int.from_bytes(
                hmac.digest(key, b"pilotbind/evaluation/" + s.to_bytes(8, "big"), "sha256"), "big"
            )
        )
        for s in seeds
    ]


def timed(backend, fn, *args):
    cuda = backend.torch.cuda
    cuda.synchronize()
    start = time.perf_counter()
    result = fn(*args)
    cuda.synchronize()
    return result, time.perf_counter() - start


def runtime_id():
    return {
        "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
        "pid": os.getpid(),
    }


class System:
    def __init__(self, method, backend, variant=None):
        if (method in BASES) != (variant is None):
            raise ValueError("Reader does not agree with the declared issuer")
        self.method = method
        self.backend = backend
        self.variant = variant
        self.steps = 50 if variant is None else variant.steps
        if variant is None:
            self.reader = family(method).Adapter(method, backend)
        else:
            self.reader = Reader(
                backend, variant.recipe.strength, guard=variant.guard, accept=variant.accept
            )

    def generate(self, rows, keys):
        if len(set(keys)) != 1:
            raise ValueError("Split a batch at an issuer boundary")
        names = [r["text"] for r in rows]
        seeds = [r["seed"] for r in rows]
        indices = [r["issue"] for r in rows]
        if self.variant is None:
            return self.reader.issue(names, keys[0], seeds, indices)
        # This object owns no issued-image table, signatures or expected identities.
        key = self.reader.key(keys[0])
        return issue(
            self.backend, key, names, indices, reference_seeds(keys[0], seeds), self.variant.recipe
        )

    def read(self, images, keys):
        paths = self.backend.verification_path(images, self.steps)
        return paths, self.reader.score(images, paths, keys)

    def classify(self, raw, point=None):
        if self.variant is None:
            return family(self.method).classify(self.method, raw, point)
        return decision(raw, guard=self.variant.guard, accept=self.variant.accept)[0]


def observations(rows, task, images, paths, raw):
    return [
        {"position": r["position"], "task": task, "query": q, "trace": z, "raw": v}
        for r, q, z, v in zip(rows, pixel_digest(images), digests(paths), raw, strict=True)
    ]


def signed_batch(system, rows, folder, *, retain=True):
    b = system.backend
    keys = [master(system.method, r) for r in rows]
    originals = endpoints = clean_paths = None
    readings = []
    runtime = {}
    b.torch.cuda.reset_peak_memory_stats()
    for task in QUERY:
        if task == "clean":
            images, duration = timed(b, system.generate, rows, keys)
            originals = images
            issue_bytes = b.torch.cuda.max_memory_allocated()
            b.torch.cuda.reset_peak_memory_stats()
        else:
            # Use exactly the original protocol's edits and the published two-model Reprompt.
            images, duration = timed(b, query, b, None, rows, "pilotbind", task, originals, endpoints)
        (paths, raw), verify = timed(b, system.read, images, keys)
        verify_peak = b.torch.cuda.max_memory_allocated()
        result = observations(rows, task, images, paths, raw)
        readings.extend(result)
        cost = {"render": duration, "verify": verify, "peak": verify_peak}
        if task == "clean":
            clean_paths = paths
            cost["issue_peak"] = issue_bytes
            if system.steps != 50:
                endpoints, cost["attack_only"] = timed(b, b.invert, images)
            else:
                endpoints = paths
            cost["attack_trace"] = digests(endpoints)
        if retain:
            cache(folder / (task + ".npz"), folder.name, images, paths)
        runtime[task] = cost
        b.torch.cuda.reset_peak_memory_stats()
    wrong = [master(system.method, r, True) for r in rows]
    if any(a == w for a, w in zip(keys, wrong, strict=True)):
        raise ValueError("Unchanged issuer in wrong-key check")
    raw, dt = timed(b, system.reader.score, originals, clean_paths, wrong)
    readings += observations(rows, "wrong_key", originals, clean_paths, raw)
    runtime["wrong_key"] = {"read": dt}
    return readings, runtime


def record(method, variant, rows, stamp, scores, times):
    data = {
        "method": method,
        "variant": None if variant is None else asdict(variant),
        "panel": rows[0]["phase"],
        "first": rows[0]["position"],
        "stamp": stamp,
        "runtime": times,
        "device": runtime_id(),
        "scores": scores,
    }
    return {**data, "digest": digest(data)}


def validate(data, method, variant, rows, stamp, null=False):
    if (
        data["method"] != method
        or data["stamp"] != stamp
        or data["panel"] != rows[0]["phase"]
        or data["first"] != rows[0]["position"]
        or data["digest"] != digest({k: v for k, v in data.items() if k != "digest"})
        or digest(data["variant"]) != digest(asdict(variant) if variant is not None else None)
    ):
        raise ValueError("Unexpected batch identity")
    tasks = ("unmarked",) if null else CONDITIONS
    expected = [(r["position"], t) for t in tasks for r in rows]
    if expected != [(v["position"], v["task"]) for v in data["scores"]] or set(tasks) != set(
        data["runtime"]
    ):
        raise ValueError("Missing or reordered measurements")
    if not null:
        for orig, other in zip(data["scores"][: len(rows)], data["scores"][-len(rows) :], strict=True):
            if (orig["query"], orig["trace"]) != (other["query"], other["trace"]):
                raise ValueError("Wrong-key query mismatch")
    for task, times in data["runtime"].items():
        if any(not np.isfinite(x) or x < 0 for k, x in times.items() if k != "attack_trace"):
            raise ValueError(f"Invalid time or memory for {task}")
    return data


def score_file(directory, method, position):
    return directory / "scores" / method / f"{position:04d}.json.gz"


def pixels(directory, method, position, stamp):
    return directory / "pixels" / method / f"{position:04d}" / stamp


def execute(system, rows, directory, stamp, *, retain=True):
    method = system.method
    start = time.perf_counter()
    print("start", method, rows[0]["phase"], len(rows), stamp, flush=True)
    for off in range(0, len(rows), 4):
        block = rows[off : off + 4]
        first = block[0]["position"]
        if len(block) != 4 or first % 4:
            raise ValueError("Expected four consecutive sources")
        f = score_file(directory, method, first)
        if not f.exists():
            scores, cost = signed_batch(
                system, block, pixels(directory, method, first, stamp), retain=retain
            )
            payload = record(method, system.variant, block, stamp, scores, cost)
            validate(payload, method, system.variant, block, stamp)
            save_once(f, payload)
        data = validate(load(f), method, system.variant, block, stamp)
        cost = data["runtime"]
        print(
            "batch",
            method,
            first,
            "issue",
            round(cost["clean"]["render"] / 4, 3),
            "verify",
            round(sum(cost[t]["verify"] for t in QUERY) / 32, 3),
            "elapsed",
            round(time.perf_counter() - start, 1),
            flush=True,
        )
    print("complete", method, len(rows), flush=True)


def fingerprint_files(files):
    return {f.name: hash_bytes(f.read_bytes().replace(b"\r\n", b"\n")) for f in files}
