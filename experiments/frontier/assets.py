"""Hash the offline image models, captioning assets and frozen pre-processors on the GPU host."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from experiments.sd21.assets import capture, file_hash

from .suite import load, save_once


def snapshots():
    from .semantic import EXPECTED

    outcome = capture()
    files = outcome["files"]
    for name, candidates in {
        "dinov2": ["preprocessor_config.json"],
        "clip": [
            "preprocessor_config.json",
            "model.safetensors",
            "merges.txt",
            "vocab.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "config.json",
            "special_tokens_map.json",
        ],
        "seal_blip2": [
            "generation_config.json",
            "preprocessor_config.json",
            "processor_config.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model.safetensors.index.json",
            "config.json",
            "added_tokens.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "spiece.model",
        ],
        "seal_embed": [
            "1_Pooling/config.json",
            "config.json",
            "config_sentence_transformers.json",
            "model.safetensors",
            "modules.json",
            "sentence_bert_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
        ],
    }.items():
        base = Path(os.environ["PILOTBIND_" + name.upper()])
        files.setdefault(name, {}).update({s: file_hash(base / s) for s in candidates})
    for name in ("sembind", "sembind_model"):
        files[name] = file_hash(Path(os.environ["PILOTBIND_" + name.upper()]))
    semantic = Path(os.environ["PILOTBIND_SEMANTIC"])
    files["semantic"] = {k: file_hash(semantic / k) for k in EXPECTED}
    if {k: item["sha256"] for k, item in files["semantic"].items()} != EXPECTED:
        raise ValueError("Unexpected semantic model fingerprint")
    return outcome


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    doc = snapshots()
    if args.file.exists():
        if doc != load(args.file):
            raise ValueError("Unexpected environment or model")
    else:
        save_once(args.file, doc)
    print("verified", sorted(doc["files"]))


if __name__ == "__main__":
    main()
