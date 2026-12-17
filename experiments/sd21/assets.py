"""Fingerprint already-staged research assets on the GPU server. Never fetch a model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

from pilotbind.images import Assets

FILES = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "unet/config.json",
    "unet/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/tokenizer_config.json",
    "tokenizer/special_tokens_map.json",
    "feature_extractor/preprocessor_config.json",
)
PACKAGES = (
    "numpy",
    "scipy",
    "ldpc",
    "pillow",
    "torch",
    "torchvision",
    "transformers",
    "diffusers",
    "huggingface-hub",
    "safetensors",
    "accelerate",
    "tokenizers",
)


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return {"bytes": path.stat().st_size, "sha256": h.hexdigest()}


def capture():
    if sys.platform != "linux" or os.getenv("PILOTBIND_REMOTE") != "1":
        raise RuntimeError("Inspect staged assets only on the remote research server")
    assets = Assets.from_env(transfer=True)
    files = {"sscd": file_hash(assets.sscd)}
    for model, names in (
        ("sd21", FILES),
        ("sd15", FILES + ("safety_checker/config.json", "safety_checker/model.safetensors")),
        ("dinov2", ("config.json", "model.safetensors")),
    ):
        base = getattr(assets, model)
        files[model] = {name: file_hash(base / name) for name in names}
    return {
        "files": files,
        "python": platform.python_version(),
        "packages": {name: version(name) for name in PACKAGES},
    }


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--snapshot", type=Path)
    mode.add_argument("--check", type=Path)
    args = p.parse_args()
    raw = capture()
    if args.snapshot:
        with args.snapshot.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(raw, sort_keys=True, indent=2) + "\n")
    else:
        expected = json.loads(args.check.read_bytes())
        for k in raw:
            if raw[k] != expected[k]:
                raise ValueError(f"Environment differs in {k}")
        print("Verified Python, package versions and asset digests")


if __name__ == "__main__":
    main()
