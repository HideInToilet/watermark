"""Command-line interface to the single calibrated issuer and blind verifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

from . import __version__
from .api import deployed_policy, issue, verify
from .channel import INSTANCE, WEIGHTS
from .images import Assets, Backend
from .keys import create, verifier_key


def info():
    policy = deployed_policy()
    body = json.dumps(policy.to_dict(), sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    required = ["PILOTBIND_SD21", "PILOTBIND_SSCD"]
    if not policy.instance_only:
        required.append("PILOTBIND_DINOV2")
    return {
        "method": "PilotBind",
        "package": __version__,
        "policy": policy.version,
        "policy_sha256": hashlib.sha256(body).hexdigest(),
        "calibration_digest": policy.calibration_digest,
        "descriptor_weights": dict(INSTANCE if policy.instance_only else WEIGHTS),
        "required_assets": required,
        "resolution": 512,
    }


def pipeline():
    return Backend(Assets.from_env(instance_only=deployed_policy().instance_only))


def execute(args):
    if args.command == "info":
        return info()
    if args.command == "keygen":
        create(args.key)
        return {"created": True}
    if args.command == "issue":
        if args.out.exists() or args.out.is_symlink() or args.out.suffix.lower() != ".png":
            raise ValueError("Choose a new PNG file")
        if not args.prompt.strip():
            raise ValueError("Expected a nonempty prompt")
        if not args.key.is_file():
            raise ValueError("Supply a private key store created with keygen")
        index, image = issue(pipeline(), args.key, args.prompt)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as file:
            image.save(file, format="PNG")
        return {"index": index, "image": str(args.out)}
    from PIL import Image

    policy = deployed_policy()
    key = verifier_key(args.key)
    with Image.open(args.image) as im:
        return verify(pipeline(), key, policy, im).summary()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pilotbind", description="Blind SD 2.1 watermarking")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "info", help="describe the packaged method and required assets without loading models"
    )
    for name, help_text in (
        ("keygen", "create a fresh private issuer key"),
        ("issue", "generate a watermarked PNG"),
        ("verify", "read a query image without an expected index or prompt"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--key", type=Path, required=True, help="private .sqlite key store")
        if name == "issue":
            command.add_argument("--prompt", required=True)
            command.add_argument("--out", type=Path, required=True)
        if name == "verify":
            command.add_argument("--image", type=Path, required=True)
    try:
        result = execute(parser.parse_args(argv))
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, OverflowError, sqlite3.Error, RuntimeError) as exc:
        parser.error(str(exc))
