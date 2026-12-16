"""Command-line interface to the calibrated, four-channel method."""

import argparse
import json
from pathlib import Path

from .api import issue, verify
from .decision import Policy
from .images import Assets, Backend
from .keys import create, verifier_key


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pilotbind")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("keygen", "issue", "verify"):
        command = sub.add_parser(name)
        command.add_argument("--key", type=Path, required=True, help="private .sqlite key store")
        if name == "issue":
            command.add_argument("--prompt", required=True)
            command.add_argument("--out", type=Path, required=True)
        if name == "verify":
            command.add_argument("--image", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "keygen":
        create(args.key)
        result = {"created": True}
    elif args.command == "issue":
        if args.out.exists() or args.out.suffix.lower() != ".png":
            parser.error("choose a new PNG file")
        index, image = issue(Backend(Assets.from_env()), args.key, args.prompt)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as file:
            image.save(file, format="PNG")
        result = {"index": index, "image": str(args.out)}
    else:
        from PIL import Image

        policy = Policy.load(Path(__file__).with_name("policy.json"))
        key = verifier_key(args.key)
        with Image.open(args.image) as im:
            result = verify(Backend(Assets.from_env()), key, policy, im).summary()
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
