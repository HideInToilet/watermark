"""Key material and monotone, crash-safe issue numbers for one local issuer."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path

from .carrier import BlindGSPP


def create(path: Path) -> None:
    if path.suffix != ".sqlite":
        raise ValueError("Choose a private .sqlite key store")
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE issuer (id INTEGER PRIMARY KEY CHECK(id=1), "
            "seed BLOB NOT NULL CHECK(length(seed)=32), next_id INTEGER NOT NULL)"
        )
        db.execute("INSERT INTO issuer VALUES (1,?,0)", (os.urandom(32),))


def _connect(path: Path, mode: str):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Supply the regular issuer key store")
    if os.name == "posix" and path.stat().st_mode & 0o077:
        raise PermissionError("Keep the key file accessible only to its owner")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=" + mode, uri=True, timeout=20)


def verifier_key(path: Path) -> BlindGSPP:
    with closing(_connect(path, "ro")) as db:
        (seed,) = db.execute("SELECT seed FROM issuer WHERE id=1").fetchone()
    return BlindGSPP.keygen("pilotbind-v1", seed)


def reserve(path: Path) -> int:
    """Commit first so a generation failure cannot cause reuse on retry."""
    with closing(_connect(path, "rw")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        (number,) = db.execute("SELECT next_id FROM issuer WHERE id=1").fetchone()
        if type(number) is not int or not 0 <= number < 2**32:
            raise OverflowError("Rotate the key before issuing further images")
        db.execute("UPDATE issuer SET next_id=? WHERE id=1", (number + 1,))
    return number
