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


def _record(db):
    row = db.execute("SELECT seed,next_id FROM issuer WHERE id=1").fetchone()
    if row is None or not isinstance(row[0], bytes) or len(row[0]) != 32:
        raise ValueError("Invalid issuer store")
    return row


def verifier_key(path: Path) -> BlindGSPP:
    with closing(_connect(path, "ro")) as db:
        seed, _ = _record(db)
    return BlindGSPP.keygen("pilotbind-v1", seed)


def _reserve_record(path: Path) -> tuple[bytes, int]:
    """Commit first so a generation failure cannot cause reuse on retry."""
    with closing(_connect(path, "rw")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        seed, number = _record(db)
        if type(number) is not int or not 0 <= number < 2**32:
            raise OverflowError("Rotate the key before issuing further images")
        db.execute("UPDATE issuer SET next_id=? WHERE id=1", (number + 1,))
    return seed, number


def reserve(path: Path) -> int:
    """Commit a number without generating an image."""
    return _reserve_record(path)[1]


def issuance_key(path: Path) -> tuple[BlindGSPP, int]:
    """Read the key and reserve its index in the same database transaction."""
    seed, index = _reserve_record(path)
    return BlindGSPP.keygen("pilotbind-v1", seed), index
