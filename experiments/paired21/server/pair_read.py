"""Evaluate a sealed RGB release at two frozen operating points."""
from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.frontier.run import query, digests
from pilotbind.lite.response import ResponseReader
from pair_issue import (ROOT, OUT, C, T, TW, TASKS, METHODS, BENIGN, Assets, LiteBackend, digest,
                        sha, models, variant, locked, batches, load, batchfile, cohort, pixel_digest,
                        key, write, engine)

V = C / "scores"
PIXELS = C / "queries"


def plan():
    return dict(release=locked(), reader=sha(__file__), reads={T:[20, 50], TW:[50]},
                tasks=[*TASKS, "wrong_key", "unsigned"], surrogate="SD 1.5 inversion and regeneration")


def prepare():
    for p in (V, PIXELS):
        p.mkdir(parents=True, exist_ok=True)
    out = OUT / "reader.json"
    if not out.exists():
        write(out, plan())
    assert json.loads(out.read_bytes()) == plan()
    print("reader", digest(plan()))


def stamp():
    obj = plan()
    assert obj == json.loads((OUT / "reader.json").read_bytes())
    return digest(obj)


def name(i, m):
    return V / f"{i:04}_{m}.json"


def rgb(i, m, task):
    return PIXELS / f"{i:04}_{m}_{task}.npz"


def save_rgb(i, m, task, images):
    p = rgb(i, m, task)
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, images=np.stack([np.asarray(x) for x in images]), hashes=pixel_digest(images))
    tmp.replace(p)


def load_rgb(i, m, task):
    with np.load(rgb(i, m, task), allow_pickle=False) as f:
        imgs = [Image.fromarray(x) for x in f["images"]]
        assert f["hashes"].tolist() == pixel_digest(imgs)
    return imgs


def evaluate(b, proxy, systems, reader, i, stamp, release):
    """Only RGB, its blind inversion and the claimed issuer key enter the readers."""
    originals = load(i, release)
    rows = cohort()[i:i+4]
    source = sha(batchfile(i))
    order = METHODS if (i//4)%2 == 0 else METHODS[::-1]
    unsigned50 = None
    for m in order:
        dest = name(i, m)
        if dest.exists():
            validate(i, m, stamp, source)
            continue
        begin = time.monotonic()
        clean = originals[m]
        keys = [key(m, r) for r in rows]
        wrong = [key(m, r, True) for r in rows]
        assert len(set(keys)) == 1 and set(keys).isdisjoint(wrong)
        system = systems[m]
        paths50 = paths20 = endpoint = None
        obs = []
        runtime = {}
        b.torch.cuda.reset_peak_memory_stats()
        for task in (*TASKS, "wrong_key", "unsigned"):
            t = time.monotonic()
            which = wrong if task == "wrong_key" else keys
            if task in ("clean", "wrong_key"):
                images = clean
            elif task == "unsigned":
                images = originals[task]
            elif task == "reprompt_full15":
                inv = proxy.invert(clean)
                images = query(proxy, None, rows, "pilotbind", "reprompt_sd15", clean, inv)
                assert set(pixel_digest(images)).isdisjoint(pixel_digest(clean))
            else:
                images = query(b, None, rows, "pilotbind", task, clean, endpoint)
            elapsed = time.monotonic()-t
            if task == "wrong_key":
                p50 = endpoint
            elif task == "unsigned" and unsigned50 is not None:
                p50 = unsigned50
            else:
                p50 = b.verification_path(images, 50)
            if task == "clean":
                endpoint = p50
            if task == "unsigned":
                unsigned50 = p50
            px = pixel_digest(images)
            trace50 = digests(p50)
            a50 = (reader if m == T else system.reader).score(images, p50, which)
            assert digests(p50) == trace50
            if m == T:
                p20 = paths20 if task == "wrong_key" else b.verification_path(images, 20)
                if task == "clean":
                    paths20 = p20
                trace20 = digests(p20)
                native = system.reader.score(images, p20, which)
                assert digests(p20) == trace20
            else:
                native, trace20 = a50, trace50
            assert px == pixel_digest(images) and len(px) == 4
            runtime[task] = dict(edit=elapsed, total=time.monotonic()-t)
            if task not in ("clean", "unsigned", "wrong_key"):
                save_rgb(i, m, task, images)
            for r, p, f, n, a, z in zip(rows, px, a50, native, trace50, trace20, strict=True):
                obs.append(dict(position=r["position"], task=task, image=p, trace50=a, native_trace=z,
                                raw50=f, native=n, decision=system.classify(n)))
        write(dest, dict(method=m, stamp=stamp, source=source, observations=obs, runtime=runtime,
                         peak=b.torch.cuda.max_memory_allocated(), elapsed=time.monotonic()-begin))
        validate(i, m, stamp, source)


def validate(i, m, stamp, source):
    result = json.loads(name(i, m).read_bytes())
    assert (result["method"], result["stamp"], result["source"]) == (m, stamp, source)
    obs = result["observations"]
    assert [(r["task"], r["position"]) for r in obs] == [
        (t, j) for t in (*TASKS, "wrong_key", "unsigned") for j in range(i, i+4)]
    for c, w in zip(obs[:4], obs[-8:-4], strict=True):
        assert all(c[k] == w[k] for k in ("image", "native_trace", "trace50"))
    if m == TW:
        assert all(v["native"] == v["raw50"] and v["native_trace"] == v["trace50"] for v in obs)
    return result


def main():
    job, release = stamp(), locked()
    work = batches()
    assert all(batchfile(i).exists() for i in work)
    start = time.monotonic()
    b = LiteBackend(Assets.from_env(transfer=False))
    systems = models(b)
    reader = ResponseReader(b, variant().recipe.strength)
    a = Assets.from_env(transfer=True, instance_only=True)
    proxy = LiteBackend(replace(a, sd21=a.sd15))
    proxy.transfer = proxy.pipe
    assert proxy.assets.sd21 == a.sd15 == proxy.assets.sd15 and proxy.pipe is proxy.transfer
    print("loaded", os.environ["CARD"], job, round(time.monotonic()-start, 1), flush=True)
    for j, i in enumerate(work):
        evaluate(b, proxy, systems, reader, i, job, release)
        print("verified", j+1, len(work), i, round(time.monotonic()-start, 1), flush=True)
    print("finished", len(work), flush=True)


if __name__ == "__main__":
    main()
