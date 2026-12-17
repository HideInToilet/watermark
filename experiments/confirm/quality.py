"""Check paired LPIPS and RGB fidelity only on byte-verified research releases."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.sd21.archive import require
from experiments.sd21.assets import file_hash
from experiments.sd21.idle import reserve
from experiments.sd21.prepare import prepare
from experiments.sd21.protocol import ARMS, digest, hash_bytes, rng_for, source_index, trial_key
from experiments.sd21.run import write_locked
from pilotbind.channel import Sketch
from pilotbind.images import Assets, Backend

from .replay import DEST, PIN, load_panel
from .run import blocks, fingerprint, table

ALEXNET = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
LPIPS = "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"


def load_metric(torch):
    import lpips

    trunk = Path(torch.hub.get_dir()) / "checkpoints" / "alexnet-owt-7be5be79.pth"
    heads = Path(lpips.__file__).parent / "weights/v0.1/alex.pth"
    require(version("lpips") == "0.1.4", "Use the staged LPIPS implementation")
    require(
        file_hash(trunk)["sha256"] == ALEXNET and file_hash(heads)["sha256"] == LPIPS,
        "LPIPS assets do not match the recorded versions",
    )
    with patch.object(
        torch.hub, "download_url_to_file", side_effect=RuntimeError("Offline research only")
    ):
        return lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().to("cuda")


def expected(records):
    return {(r["position"], arm): r for arm in ARMS for r in records[arm] if r["condition"] == "clean"}


def verify_images(images, refs):
    for picture, sha in zip(images, refs, strict=True):
        require(hash_bytes(picture.tobytes()) == sha, "Rendered pixels differ from the paired study")


def distances(torch, metric, before, after):
    a = np.stack([np.asarray(x, dtype=np.uint8) for x in before])
    b = np.stack([np.asarray(x, dtype=np.uint8) for x in after])
    errors = np.mean(((a.astype(float) - b.astype(float)) / 255.0) ** 2, axis=(1, 2, 3))

    def view(x):
        return torch.from_numpy(x).permute(0, 3, 1, 2).float().to("cuda").div(127.5).sub(1.0)

    with torch.inference_mode():
        scores = metric(view(a), view(b)).flatten().cpu().tolist()
    return [
        {
            "lpips": float(d),
            "rgb_mse": float(mse),
            "psnr_db": -10.0 * math.log10(float(mse)) if mse > 0.0 else None,
        }
        for d, mse in zip(scores, errors, strict=True)
    ]


def inspect_block(model, metric, texts, refs, block, positions):
    key = trial_key(block)
    ids = [source_index(p) for p in positions]
    signs = [key.encode_signs(i, rng_for(f"{block}/{i}/signs"))[0] for i in ids]
    sketches = [Sketch(key.k_prng, i) for i in ids]
    raw = np.stack([s.draft(v) for s, v in zip(sketches, signs, strict=True)])
    before = model.generate(texts, raw)
    features = model.features(before)
    output = []
    for arm in ARMS:
        single = arm == "instance"
        target = [refs[p, arm] for p in positions]
        verify_images(before, [r["audit"]["draft_hash"] for r in target])
        latents = np.stack(
            [
                s.embed(sign, {"sscd": f["sscd"]} if single else f, instance_only=single)
                for s, sign, f in zip(sketches, signs, features, strict=True)
            ]
        )
        after = model.generate(texts, latents)
        verify_images(after, [r["query_hash"] for r in target])
        for ref, measures in zip(target, distances(model.torch, metric, before, after), strict=True):
            output.append(
                {
                    "position": ref["position"],
                    "uid": ref["uid"],
                    "block": block,
                    "arm": arm,
                    "draft": ref["audit"]["draft_hash"],
                    "release": ref["query_hash"],
                    **measures,
                }
            )
    return output


def validate(record, refs, block, positions):
    require(
        record["study"] == PIN
        and record["weights"] == [ALEXNET, LPIPS]
        and digest(record["rows"]) == record["data"],
        "Changed quality receipt",
    )
    require(
        [(v["position"], v["arm"]) for v in record["rows"]]
        == [(p, a) for a in ARMS for p in positions],
        "Missing or out-of-order pair",
    )
    for v in record["rows"]:
        ref = refs[v["position"], v["arm"]]
        require(
            v["draft"] == ref["audit"]["draft_hash"]
            and v["release"] == ref["query_hash"]
            and ref["uid"] == v["uid"]
            and ref["block"] == block == v["block"],
            "Incorrect source",
        )
        require(
            math.isfinite(v["lpips"]) and 0.0 <= v["rgb_mse"] <= 1.0, "Invalid fidelity measurement"
        )
        if v["rgb_mse"] == 0:
            require(v["psnr_db"] is None, "An exact match has unbounded PSNR")
        else:
            require(abs(v["psnr_db"] + 10 * math.log10(v["rgb_mse"])) < 1.0e-10, "Inconsistent PSNR")
    return record["rows"]


def code_pin():
    return digest(
        {
            "study": fingerprint(),
            "quality": hash_bytes(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
        }
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument(
        "--input", type=Path, default=DEST / "blocks", help="Frozen paired measurements"
    )
    args = parser.parse_args()
    os.umask(0o077)
    refs = expected(load_panel(args.input)[0])
    spec = prepare(json.loads(args.captions.read_bytes())["annotations"], {}, table())
    prompts = [r["prompt"] for r in spec["sources"]]
    pin = code_pin()
    print("quality", len(refs), "pin", pin, flush=True)
    if args.check_inputs:
        return
    reserve()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    model = metric = None
    for block, positions in blocks():
        path = args.out / f"{block}.json"
        if not path.exists():
            if model is None:
                model = Backend(Assets.from_env())
                metric = load_metric(model.torch)
            rows = inspect_block(model, metric, [prompts[p] for p in positions], refs, block, positions)
            record = {
                "study": PIN,
                "code": pin,
                "weights": [ALEXNET, LPIPS],
                "rows": rows,
                "data": digest(rows),
            }
            write_locked(path, record)
        stored = json.loads(path.read_bytes())
        require(stored["code"] == pin, "Quality acquisition code mismatch")
        validate(stored, refs, block, positions)
        print("complete", block, round(time.monotonic() - start), flush=True)
    print("finished", pin, round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    main()
