"""Score the original RGB files of an existing confirmation panel, without redrawing."""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.budget import engine, panel
from experiments.budget.controls import unsigned
from experiments.budget.preview import CONTROL, definition
from experiments.budget.protocol import CANDIDATE, EXTERNAL, arm
from experiments.frontier.controls import pixel_digest
from experiments.frontier.recover import save
from experiments.frontier.suite import load
from experiments.sd21.protocol import digest

from .features import Inception, TextImage, server, source_tag

BASE = ("real", "unsigned", *EXTERNAL, CANDIDATE)
AVAILABLE = (*BASE, CONTROL, "pilotbind", "pilotbind_2p")


def rgb(work, method, group):
    if method == "real":
        photos = Path(os.environ["PILOTBIND_NULL_IMAGES"])
        out = []
        for r in group:
            if r["dataset"] != "val":
                continue
            with Image.open(photos / f"{r['uid']:012d}.jpg") as image:
                out.append(image.convert("RGB"))
        return out
    if method == "unsigned":
        return unsigned(None, work, group, reference=True)[0]
    start = group[0]["position"]
    tag, v = definition() if method == CONTROL else arm(method)
    signed = load(engine.score_file(work / "test", method, start))
    signed = engine.validate(signed, method, v, group, tag)
    f = engine.pixels(work / "test", method, start, tag) / "clean.npz"
    with np.load(f, allow_pickle=False) as z:
        images = [Image.fromarray(x) for x in z["images"]]
        if str(z["signature"]) != tag or pixel_digest(images) != z["pixels"].tolist():
            raise ValueError("Modified release")
    if any(v["task"] != "clean" for v in signed["scores"][:4]) or pixel_digest(images) != [
        v["query"] for v in signed["scores"][:4]
    ]:
        raise ValueError("Verifier and quality evaluation must see identical pixels")
    return images


def pixelsig(images):
    return [hashlib.sha256(im.tobytes()).hexdigest() for im in images]


def extract(work, method, metric, model, rows, tag):
    positions = []
    hashes = []
    panels = []
    start = time.monotonic()
    for i in range(0, 500, 4):
        group = rows[i : i + 4]
        images = rgb(work, method, group)
        chosen = group if method != "real" else group[::2]
        if len(images) != len(chosen) or [g["dataset"] for g in group] != ["val", "SDP"] * 2:
            raise ValueError("Incorrect position or stratum")
        if method != "real" and metric == "fid":
            chosen, images = group[::2], images[::2]
        positions.extend(r["position"] for r in chosen)
        hashes.extend(pixelsig(images))
        if model is not None:
            v = model(images) if metric == "fid" else model(images, [r["text"] for r in chosen])
            panels.append(v)
        if (i + 4) % 100 == 0 and model is not None:
            print(metric, method, i + 4, round(time.monotonic() - start, 2), flush=True)
    expected = 250 if metric == "fid" or method == "real" else 500
    if positions != list(range(0, 500, 500 // expected)) or len(set(hashes)) != expected:
        raise ValueError("Repeated or missing image")
    ident = digest(
        {
            "method": method,
            "metric": metric,
            "assets": tag,
            "positions": positions,
            "images": hashes,
            "prompts": [rows[i]["sha256"] for i in positions],
        }
    )
    return ident, positions, hashes, np.concatenate(panels) if panels else None


def verify(f, metric, identity, positions, pixels):
    with np.load(f, allow_pickle=False) as z:
        a = z["values"]
        if (
            str(z["signature"]) != identity
            or list(z["positions"]) != positions
            or list(z["pixels"]) != pixels
        ):
            raise ValueError("Different quality inputs")
        if str(z["checksum"]) != hashlib.sha256(a.tobytes()).hexdigest() or not np.isfinite(a).all():
            raise ValueError("Changed features")
        if a.shape != ((len(positions), 2048) if metric == "fid" else (len(positions),)):
            raise ValueError("Invalid output shape")
        if metric == "clip" and abs(a).max() > 1.00001:
            raise ValueError("Invalid text score")
        return a


def path(work, metric, method):
    return work / "image_quality" / "confirmation" / metric / (method + ".npz")


def recover(work, metric, method, rows):
    f = path(work, metric, method)
    ident, positions, pixels, _ = extract(work, method, metric, None, rows, source_tag())
    return verify(f, metric, ident, positions, pixels), pixels


def run(work, metric, methods, cpu, wait):
    import fcntl

    server()
    if not cpu:
        engine.ready(wait)
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Expected distinct methods")
    rows = panel.read(work, "test")
    root = work / "image_quality"
    tag = source_tag()
    model = None
    for m in methods:
        f = path(work, metric, m)
        f.parent.mkdir(parents=True, exist_ok=True)
        with f.with_suffix(".lock").open("ab") as fp:
            fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not f.exists():
                if model is None:
                    model = (Inception if metric == "fid" else TextImage)(root, cpu=cpu)
                ident, positions, pixels, values = extract(work, m, metric, model, rows, tag)
                save(
                    f,
                    signature=ident,
                    positions=positions,
                    pixels=pixels,
                    values=values,
                    checksum=hashlib.sha256(values.tobytes()).hexdigest(),
                )
                verify(f, metric, ident, positions, pixels)
            else:
                recover(work, metric, m, rows)
            print("verified", metric, m, flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("metric", choices=("fid", "clip"))
    cli.add_argument("methods", nargs="+", choices=AVAILABLE)
    cli.add_argument("--cpu", action="store_true")
    cli.add_argument("--wait", type=int, default=0)
    a = cli.parse_args()
    os.umask(0o077)
    run(a.work, a.metric, a.methods, a.cpu, a.wait)


if __name__ == "__main__":
    main()
