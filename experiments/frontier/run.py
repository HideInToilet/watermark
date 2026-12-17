"""Paired SD 2.1 study. Each saved batch is atomic, replayable, and bound to the input panel."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.sd21.idle import reserve
from experiments.sd21.protocol import hash_bytes, transforms
from pilotbind.images import Assets, Backend
from pilotbind.trajectory import STEPS

from .controls import BATCH, load_batch, pixel_digest
from .inputs import prompts
from .recover import save
from .suite import (
    ATTACKS,
    DERIVED,
    FAMILY,
    QUERY,
    SPLITS,
    family,
    fingerprint,
    issuer_key,
    load,
    make_record,
    name,
    needs_dino,
    origin,
    save_once,
    size,
    tasks_for,
    validate_record,
)
from .witness import ISSUERS, Capture


def pixels_path(work, phase, method, first, task):
    return work / "pixels" / origin(method) / phase / f"{first:04d}" / f"{task}.npz"


def path_array(paths):
    out = np.stack([[p[i] for i in STEPS] for p in paths])
    if out.dtype != np.float32 or not np.isfinite(out).all():
        raise ValueError("Invalid inversion state")
    return out


def digests(paths):
    return [hash_bytes(t.tobytes()) for t in path_array(paths)]


def cache(path, signature, images, traces):
    path.parent.mkdir(parents=True, exist_ok=True)
    save(
        path,
        signature=signature,
        images=np.stack([np.asarray(im) for im in images]),
        traces=path_array(traces),
        pixels=pixel_digest(images),
        path_hashes=digests(traces),
        steps=STEPS,
    )


def read_cache(path, signature):
    with np.load(path, allow_pickle=False) as f:
        if str(f["signature"]) != signature or f["steps"].tolist() != list(STEPS):
            raise ValueError("Changed study settings")
        images = [Image.fromarray(x) for x in f["images"]]
        paths = [dict(zip(STEPS, t, strict=True)) for t in f["traces"]]
        if f["pixels"].tolist() != pixel_digest(images) or f["path_hashes"].tolist() != digests(paths):
            raise ValueError("Broken cached query or trajectory")
    return images, paths


def measure(adapter, images, paths, keys, positions, task):
    """Pass the verifier no source information, prompt, edit label or expected ID."""
    pix = pixel_digest(images)
    traces = digests(paths)
    result = adapter.score(images, paths, keys)
    if pix != pixel_digest(images) or traces != digests(paths):
        raise ValueError("Verifier mutated a query")
    return [
        {"position": pos, "task": task, "query": q, "trace": z, "raw": data}
        for pos, q, z, data in zip(positions, pix, traces, result, strict=True)
    ]


def query(backend, adapter, rows, method, task, original, endpoints):
    if method in DERIVED:
        raise ValueError("Role requires an already signed image")
    key = issuer_key(method, rows[0])
    if task == "clean":
        return adapter.issue(
            [r["text"] for r in rows], key, [r["seed"] for r in rows], [r["issue"] for r in rows]
        )
    if task in ATTACKS:
        # Published basic Reprompt. Only the public target and empty-prompt
        # inversion of the released RGB image enter the generation call.
        return backend.generate(
            [r["target"] for r in rows],
            np.stack([p[50] for p in endpoints]),
            transfer=(task == "reprompt_sd15"),
        )
    return [
        transforms(im, task, f"paired/{r['seed']}/{task}") for im, r in zip(original, rows, strict=True)
    ]


def evaluate(backend, adapter, work, rows, method, signature):
    start = time.monotonic()
    phase, first = rows[0]["phase"], rows[0]["position"]
    keys = [issuer_key(method, r) for r in rows]
    positions = [r["position"] for r in rows]
    runtime, scores = {}, []
    if phase.startswith("null_"):
        images, paths = load_batch(work / "controls" / phase / f"{first:04d}.npz", rows)
        t = time.monotonic()
        scores = measure(adapter, images, paths, keys, positions, "unmarked")
        runtime["unmarked"] = {"read": time.monotonic() - t}
    else:
        if len(set(keys)) != 1:
            raise ValueError("Split an issuance batch at a key boundary")
        original, endpoints = None, None
        if method in DERIVED:
            base = origin(method)
            source = load(name(work, phase, base, first))
            previous = validate_record(source, base, rows, signature)
            refs = {(v["position"], v["task"]): (v["query"], v["trace"]) for v in previous}
        else:
            refs = {}
        required = tasks_for(method, phase)
        for task in QUERY:
            if task not in required:
                continue
            file = pixels_path(work, phase, method, first, task)
            cost = {}
            record_issuer = phase == "test" and method in ISSUERS and task == "clean"
            receipt = file.with_name("carrier.json")
            if file.exists():
                images, paths = read_cache(file, signature)
                cost["cache"] = True
                if record_issuer:
                    issued = adapter.backend.finish(method, rows, receipt, cached=True)
            else:
                t = time.monotonic()
                if task == "clean" and FAMILY[method] == "semantic":
                    from .pools import release

                    images, details = release(backend, work, adapter, rows, keys[0])
                    cost.update(details)
                else:
                    images = query(backend, adapter, rows, method, task, original, endpoints)
                cost["generate"] = time.monotonic() - t
                if record_issuer:
                    issued = adapter.backend.finish(method, rows, receipt, cached=False)
                t = time.monotonic()
                paths = backend.invert(images)
                cost["invert"] = time.monotonic() - t
                cache(file, signature, images, paths)
            if task == "clean":
                original, endpoints = images, paths
            t = time.monotonic()
            observed = measure(adapter, images, paths, keys, positions, task)
            if record_issuer:
                for row, layers in zip(observed, issued, strict=True):
                    row["issuance"] = layers
            scores.extend(observed)
            cost["read"] = time.monotonic() - t
            runtime[task] = cost
        if "wrong_key" in required:
            t = time.monotonic()
            wrong = [issuer_key(method, r, wrong=True) for r in rows]
            scores.extend(measure(adapter, original, endpoints, wrong, positions, "wrong_key"))
            runtime["wrong_key"] = {"read": time.monotonic() - t}
        if refs and refs != {(v["position"], v["task"]): (v["query"], v["trace"]) for v in scores}:
            raise ValueError("A verification-only method changed the base queries")
    runtime["wall"] = time.monotonic() - start
    return make_record(method, rows, scores, signature, runtime)


def configure(adapter, method, work, phase, signature):
    from .points import verify

    if phase in ("test", "null_test"):
        from .study import group_for, require_points

        require_points(work, signature, group_for([method]))
        spec = load(work / "points" / f"{method}.json")
        verify(spec, method, signature)
    if FAMILY[method] == "pgid" and phase != "dev":
        spec = load(work / "points" / f"{origin(method)}.json")
        verify(spec, origin(method), signature)
        adapter.set_point(spec["matched"])


def execute(backend, work, rows, method, signature):
    phase = rows[0]["phase"]
    if phase == "test" and rows[-1]["position"] >= size(method):
        raise ValueError("Source outside this method's registered panel")
    start = time.monotonic()
    if backend is None:
        if phase != "null_cal" or method not in ("gspp", "gcos_gspp", "lspd_gspp"):
            raise ValueError("An offline negative trace is required for CPU scoring")
    else:
        backend.torch.cuda.reset_peak_memory_stats()
    handler = family(method)
    wrapped = Capture(backend) if phase == "test" and method in ISSUERS else backend
    adapter = handler.Adapter(method, wrapped)
    configure(adapter, method, work, phase, signature)
    for i in range(0, len(rows), BATCH):
        batch = rows[i : i + BATCH]
        first = batch[0]["position"]
        out = name(work, phase, method, first)
        if out.exists():
            scores = validate_record(load(out), method, batch, signature)
        else:
            record = evaluate(backend, adapter, work, batch, method, signature)
            scores = validate_record(record, method, batch, signature)
            save_once(out, record)
        if phase == "dev" and FAMILY[method] not in ("geometry", "semantic", "eigen", "law"):
            print(
                "diagnostic",
                method,
                first,
                "".join(handler.classify(method, s["raw"], None) for s in scores),
            )
        if i == 0 or (i + len(batch)) % 20 == 0 or not phase.startswith("null_"):
            print(
                "batch",
                method,
                phase,
                first,
                "n",
                len(scores),
                "seconds",
                round(time.monotonic() - start),
            )
    peak = backend.torch.cuda.max_memory_allocated() if backend is not None else 0
    print("complete", method, phase, len(rows), "peak_bytes", peak)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("phase", choices=SPLITS)
    parser.add_argument("methods", nargs="+", choices=tuple(FAMILY))
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    signature = fingerprint(args.phase)
    if args.phase == "test":
        from .expanded import expanded_prompts

        full = expanded_prompts(args.work)
        limit = min(size(m) for m in args.methods)
    else:
        full = prompts(args.work, args.phase)
        limit = len(full)
    stop = args.stop if args.stop is not None else limit
    if args.first % BATCH or stop % BATCH or not 0 <= args.first < stop <= limit:
        raise ValueError("Use complete batches from the designated panel")
    rows = full[args.first : stop]
    reserve()
    use_dino = any(needs_dino(m) for m in args.methods)
    backend = Backend(Assets.from_env(transfer=True, instance_only=not use_dino))
    for method in args.methods:
        print("start", method, args.phase, args.first, stop, signature)
        execute(backend, args.work, rows, method, signature)
        backend.torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
