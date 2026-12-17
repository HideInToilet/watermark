"""End-to-end CLI exercise in distinct processes using ephemeral private key stores."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from pilotbind.cli import info
from pilotbind.decision import N, W

from .idle import reserve
from .protocol import hash_bytes
from .run import code_digest, write_locked

PROMPT = "A small blue ceramic teapot on a wooden table by a sunlit window."


def invoke(action, key, *args):
    if action in ("issue", "verify"):
        reserve()
    command = [sys.executable, "-m", "pilotbind", action, "--key", str(key), *map(str, args)]
    t0 = time.monotonic()
    proc = subprocess.run(command, text=True, stdout=subprocess.PIPE, check=True)
    return json.loads(proc.stdout), round(time.monotonic() - t0, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists():
        parser.error("Choose a new receipt path")
    os.umask(0o077)
    reserve()
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.receipt.parent) as private:
        tmp = Path(private)
        good, other, picture = tmp / "a.sqlite", tmp / "b.sqlite", tmp / "release.png"
        for key in (good, other):
            invoke("keygen", key)
        issued, t0 = invoke("issue", good, "--prompt", PROMPT, "--out", picture)
        verified, t1 = invoke("verify", good, "--image", picture)
        wrong, t2 = invoke("verify", other, "--image", picture)
        receipt = {
            "code": code_digest(),
            "method": info(),
            "prompt": PROMPT,
            "index": issued["index"],
            "png_sha256": hash_bytes(picture.read_bytes()),
            "right_key": verified,
            "wrong_key": wrong,
            "cold_process_seconds": {"issue": t0, "verify": t1, "wrong_key": t2},
        }
        write_locked(args.receipt, receipt)
    print(
        "index",
        issued["index"],
        "right",
        verified["verdict"],
        verified["index"],
        "wrong",
        wrong["verdict"],
    )
    if verified["index"] != issued["index"] or verified["verdict"] != W or wrong["verdict"] != N:
        raise RuntimeError(
            "Unexpected decision on a fresh, randomly issued image. Inspect the receipt."
        )


if __name__ == "__main__":
    main()
