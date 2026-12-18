"""Issue and verify PilotBind Lite images on the designated inference host."""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from pilotbind.images import Assets
from pilotbind.keys import create

from .api import VERSION, deployed, issue, verify
from .backend import LiteBackend


def pipeline():
    return LiteBackend(Assets.from_env())


def execute(args):
    if args.command == "info":
        policy = deployed()
        return {
            "method": VERSION,
            "resolution": 512,
            "policy": asdict(policy),
            "guided_steps": policy.recipe.steps,
            "max_unguided_verify_steps": policy.max_verify,
            "required_assets": ["PILOTBIND_SD21", "PILOTBIND_SSCD", "PILOTBIND_DINOV2"]
            + (["PILOTBIND_LITE_RESPONSE"] if policy.response else []),
        }
    if args.command == "keygen":
        create(args.key)
        return {"created": True}
    if not args.key.is_file() or args.key.is_symlink():
        raise ValueError("Use a regular private .sqlite key store")
    if args.command == "issue":
        if args.out.exists() or args.out.is_symlink() or args.out.suffix.lower() != ".png":
            raise ValueError("Choose a new PNG file")
        if not args.prompt.strip():
            raise ValueError("Expected a nonempty prompt")
        index, image = issue(pipeline(), args.key, args.prompt)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as stream:
            image.save(stream, format="PNG")
        return {"method": VERSION, "index": index, "image": str(args.out)}
    from PIL import Image

    with Image.open(args.image) as query:
        model = deployed().response
        if model is not None:
            model.resolve()
        return verify(pipeline(), args.key, query)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="pilotbind-lite", description="Budgeted content-bound watermark"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="show step counts and the release policy without loading models")
    for operation, help_text in (
        ("keygen", "create a private issuer key"),
        ("issue", "generate one signed PNG"),
        ("verify", "verify one query with a private issuer key"),
    ):
        cmd = commands.add_parser(operation, help=help_text)
        cmd.add_argument("--key", type=Path, required=True)
        if operation == "issue":
            cmd.add_argument("--out", type=Path, required=True)
            cmd.add_argument("--prompt", required=True)
        if operation == "verify":
            cmd.add_argument("--image", type=Path, required=True)
    try:
        print(json.dumps(execute(parser.parse_args(argv)), ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, OverflowError, sqlite3.Error, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
