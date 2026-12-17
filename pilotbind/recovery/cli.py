"""CLI for the multi-state issuer and verifier, with a separate entry point for v1."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from pilotbind.images import Assets, Backend
from pilotbind.keys import create

from .api import issue, verify, verify_v1
from .verified import CHANNELS, RATES, READ_WEIGHTS


def pipeline():
    return Backend(Assets.from_env())


def execute(args):
    if args.command == "info":
        return {
            "method": "PilotBind v2",
            "resolution": 512,
            "issue_passes": 1 + len(RATES),
            "read_weights": dict(zip(CHANNELS, READ_WEIGHTS, strict=True)),
            "required_assets": ["PILOTBIND_SD21", "PILOTBIND_SSCD", "PILOTBIND_DINOV2"],
        }
    if args.command == "keygen":
        create(args.key)
        return {"created": True}
    if not args.key.is_file() or args.key.is_symlink():
        raise ValueError("Use a private key store created with keygen")
    if args.command == "issue":
        if args.out.exists() or args.out.is_symlink() or args.out.suffix.lower() != ".png":
            raise ValueError("Choose a new PNG file")
        if not args.prompt.strip():
            raise ValueError("Expected a nonempty prompt")
        number, image = issue(pipeline(), args.key, args.prompt)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as stream:
            image.save(stream, format="PNG")
        return {"index": number, "image": str(args.out)}
    from PIL import Image

    with Image.open(args.image) as query:
        reader = verify_v1 if args.command == "verify-v1" else verify
        return reader(pipeline(), args.key, query)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pilotbind-v2", description="Multi-state blind watermark")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="show the method configuration without loading model weights")
    for name, desc in (
        ("keygen", "create a private issuer key"),
        ("issue", "generate a signed PNG"),
        ("verify", "verify one image using only a key and the fixed models"),
        ("verify-v1", "read a v1 image with temporal header recovery and the v1 policy"),
    ):
        cmd = sub.add_parser(name, help=desc)
        cmd.add_argument("--key", required=True, type=Path, help="private .sqlite key store")
        if name == "issue":
            cmd.add_argument("--prompt", required=True)
            cmd.add_argument("--out", required=True, type=Path)
        if name in ("verify", "verify-v1"):
            cmd.add_argument("--image", required=True, type=Path)
    try:
        print(json.dumps(execute(parser.parse_args(argv)), ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, OverflowError, sqlite3.Error, RuntimeError) as exc:
        parser.error(str(exc))
