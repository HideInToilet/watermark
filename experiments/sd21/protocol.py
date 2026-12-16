"""Frozen split, reproducible paired issue seeds and asset checks for the SD 2.1 pilot."""

import hashlib
import json
from pathlib import Path

import numpy as np

from pilotbind.carrier import BlindGSPP

ROOT = Path(__file__).resolve().parent
SOURCE_HASH = "20b06538b6f77ac9a0c40ead7ce7447d8c41dad2e4a4251cce485c40f3f31407"
NULL_HASH = "676fcc56df5836e9e70720a5d10b3312204cf7bc184be4c547e3dc7687d4e448"
ARMS = ("main", "instance")
CHUNKS = {"calibration": (8, 8, 8), "test": (4, 4, 4, 4), "diagnostic": (3, 3)}
EDITS = (
    "jpeg70",
    "jpeg25",
    "blur3",
    "noise001",
    "noise005",
    "median7",
    "resize05",
    "bright2",
    "erasing25",
)
CAL = ("clean", "jpeg25", "blur3", "erasing25")
REPROMPT = ("reprompt_sd21", "reprompt_sd15")
PANEL = ("clean", *EDITS, "regen06", *REPROMPT)
GROUPS = {"calibration": CAL, "test": PANEL, "diagnostic": PANEL}
BATCH = 4
N_NULL = 100


def hash_bytes(b):
    return hashlib.sha256(b).hexdigest()


def digest(doc):
    return hash_bytes(
        json.dumps(
            doc, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    )


def source_table():
    raw = (ROOT / "sources.json").read_bytes().replace(b"\r\n", b"\n")
    if hash_bytes(raw) != SOURCE_HASH:
        raise ValueError("Source manifest digest mismatch")
    rows = json.loads(raw)
    table = {g: [r for r in rows if r["group"] == g] for g in (*CHUNKS, "alternate")}
    if [len(v) for v in table.values()] != [24, 16, 6, 22] or len(rows) != 68:
        raise ValueError("Source group count mismatch")
    if len({r["sha256"] for r in rows}) != len(rows) or len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Repeated source or caption")
    return table


def read_inputs(path):
    src = json.loads(Path(path).read_bytes())
    prompts = {}
    for g, recs in source_table().items():
        if len(src[g]) != len(recs):
            raise ValueError("Unmatched prompt group")
        prompts[g] = []
        for row, item in zip(recs, src[g], strict=True):
            s = item["prompt"].strip()
            if item["uid"] != row["uid"] or hash_bytes(s.encode()) != row["sha256"]:
                raise ValueError("Prompt digest or identifier mismatch")
            prompts[g].append(s)
    return prompts


def blocks(group):
    n = 0
    for i, k in enumerate(CHUNKS[group]):
        yield f"{group}-{i:02d}", list(range(n, n + k))
        n += k


def trial_seed(label: str) -> bytes:
    """Public deterministic experiment randomness. Never use for private issuance."""
    return hashlib.sha256(("pilotbind-study-sd21-v1/" + label).encode()).digest()


def trial_key(block):
    return BlindGSPP.keygen("pilotbind-study", trial_seed("key/" + block))


def rng_for(label):
    return np.random.default_rng(int.from_bytes(trial_seed(label)[:16], "big"))


def source_index(position):
    return 10_000 + 37 * position


def transforms(im, kind, seed):
    """Benign image processing at the original 512-pixel resolution."""
    from io import BytesIO

    from PIL import Image, ImageEnhance, ImageFilter

    if kind == "clean":
        return im.copy()
    if kind.startswith("jpeg") and kind in EDITS:
        f = BytesIO()
        im.save(f, format="JPEG", quality=int(kind[4:]))
        f.seek(0)
        with Image.open(f) as saved:
            return saved.convert("RGB")
    if kind == "blur3":
        return im.filter(ImageFilter.GaussianBlur(radius=3.0))
    if kind == "median7":
        return im.filter(ImageFilter.MedianFilter(size=7))
    if kind == "resize05":
        return im.resize((256, 256), Image.Resampling.BICUBIC).resize(
            (512, 512), Image.Resampling.BICUBIC
        )
    if kind == "bright2":
        return ImageEnhance.Brightness(im).enhance(2.0)
    rng = rng_for(seed)
    if kind in ("noise001", "noise005"):
        x = np.asarray(im, dtype=np.float32) / 255.0
        delta = rng.normal(0.0, 0.01 if kind == "noise001" else 0.05, size=x.shape).astype(np.float32)
        return Image.fromarray((np.clip(x + delta, 0.0, 1.0) * 255.0).round().astype(np.uint8))
    if kind == "erasing25":
        x, y = rng.integers(0, 257, size=2).tolist()
        out = im.copy()
        out.paste((0, 0, 0), (x, y, x + 256, y + 256))
        return out
    raise ValueError("Unknown edit")
