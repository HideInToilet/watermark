"""Image/text alignment of every release, an unsigned reference, and both paired rewrites."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from experiments.sd21.idle import reserve
from experiments.sd21.protocol import digest
from pilotbind.images import offline_gpu

from .controls import BATCH, pixel_digest
from .inputs import prompts
from .pools import sample
from .run import pixels_path, read_cache
from .suite import ATTACKS, FAMILY, fingerprint, load, name, origin, save_once, size, validate_record

CONDITIONS = ("clean", *ATTACKS)
RELEASES = tuple(m for m in FAMILY if m == origin(m))


class Clip:
    def __init__(self):
        torch = offline_gpu()
        from transformers import CLIPModel, CLIPProcessor

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        root = os.environ["PILOTBIND_CLIP"]
        self.torch = torch
        self.prep = CLIPProcessor.from_pretrained(root, local_files_only=True)
        self.model = (
            CLIPModel.from_pretrained(
                root,
                local_files_only=True,
                use_safetensors=True,
                torch_dtype=torch.float32,
            )
            .eval()
            .to("cuda")
        )

    def embed(self, *, text=None, images=None):
        if (images is None) == (text is None):
            raise ValueError("Supply either a text batch or an image batch")
        torch = self.torch
        with torch.inference_mode():
            if text is not None:
                batch = self.prep(text=text, padding=True, truncation=False, return_tensors="pt")
                if batch.input_ids.shape[1] > self.model.config.text_config.max_position_embeddings:
                    raise ValueError("Prompt exceeds CLIP context")
                x = self.model.get_text_features(**batch.to("cuda"))
            else:
                batch = self.prep(images=images, return_tensors="pt")
                x = self.model.get_image_features(**batch.to("cuda"))
            features = torch.nn.functional.normalize(x, dim=-1).cpu().numpy()
            if not np.allclose(np.linalg.norm(features, axis=1), 1, rtol=1e-5):
                raise ValueError("Invalid CLIP representation")
            return features


def alignment(features, sources, targets, clean):
    if not features.shape == sources.shape == targets.shape == clean.shape:
        raise ValueError("Unpaired alignment controls")
    scores = np.stack([(features * x).sum(axis=1) for x in (sources, targets, clean)], axis=1)
    if not np.isfinite(scores).all() or (np.abs(scores) > 1.00001).any():
        raise ValueError("Non-finite or unnormalized alignment")
    return [dict(zip(("source", "target", "clean_image"), map(float, r), strict=True)) for r in scores]


def batch_scores(clip, work, method, rows, signature, source, target):
    phase, first = rows[0]["phase"], rows[0]["position"]
    if method != "unsigned":
        scores = validate_record(load(name(work, phase, method, first)), method, rows, signature)
        refs = {(r["position"], r["task"]): r["query"] for r in scores}
    points = []
    for task in ("clean",) if method == "unsigned" else CONDITIONS:
        if method == "unsigned":
            images, _ = sample(None, work, rows, 0)
        else:
            images, _ = read_cache(pixels_path(work, phase, method, first, task), signature)
        vectors = clip.embed(images=images)
        if task == "clean":
            clean = vectors
        values = alignment(vectors, source, target, clean)
        for row, query, data in zip(rows, pixel_digest(images), values, strict=True):
            pos = row["position"]
            if method != "unsigned" and refs[pos, task] != query:
                raise ValueError("Different verification and quality images")
            points.append({"method": method, "task": task, "position": pos, "query": query, **data})
    payload = {
        "signature": signature,
        "phase": phase,
        "first": first,
        "method": method,
        "points": points,
    }
    return {**payload, "digest": digest(payload)}


def verify(data, rows, method, stamp):
    if (
        data["digest"] != digest({k: v for k, v in data.items() if k != "digest"})
        or data["method"] != method
        or data["first"] != rows[0]["position"]
        or data["signature"] != stamp
        or data["phase"] != rows[0]["phase"]
    ):
        raise ValueError("Invalid CLIP batch identity")
    tasks = ("clean",) if method == "unsigned" else CONDITIONS
    need = [(method, task, r["position"]) for task in tasks for r in rows]
    found = [(r["method"], r["task"], r["position"]) for r in data["points"]]
    if need != found or any(
        not -1.00001 <= r[k] <= 1.00001
        for r in data["points"]
        for k in ("source", "target", "clean_image")
    ):
        raise ValueError("Malformed CLIP evidence")
    return data["points"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("phase", choices=("dev", "test"))
    p.add_argument("methods", nargs="+", choices=("unsigned", *RELEASES))
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--stop", type=int)
    args = p.parse_args()
    os.umask(0o077)
    signature = fingerprint(args.phase)
    if args.phase == "test":
        from .expanded import expanded_prompts
        from .study import require_points

        require_points(args.work, signature)
        table = expanded_prompts(args.work)
        limit = min(size(m) for m in args.methods)
    else:
        table = prompts(args.work, args.phase)
        limit = len(table)
    stop = args.stop if args.stop is not None else limit
    if not 0 <= args.first < stop <= limit or args.first % BATCH or stop % BATCH:
        raise ValueError("Use a complete batch range")
    reserve()
    clip = Clip()
    for j in range(args.first, stop, BATCH):
        rows = table[j : j + BATCH]
        source = clip.embed(text=[v["text"] for v in rows])
        target = clip.embed(text=[v["target"] for v in rows])
        for method in args.methods:
            f = args.work / "quality" / args.phase / method / f"{j:04d}.json.gz"
            if not f.exists():
                save_once(f, batch_scores(clip, args.work, method, rows, signature, source, target))
            verify(load(f), rows, method, signature)
        print("alignment", args.phase, j, len(args.methods))
    print("complete", args.methods)


if __name__ == "__main__":
    main()
