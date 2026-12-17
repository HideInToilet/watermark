"""Rebuild source-paired tables from a verified numerical archive, without model access."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path

import numpy as np

from experiments.sd21.protocol import hash_bytes

from . import archive
from . import outcomes as o
from .controls import BATCH
from .inference import ALPHA, BOOTSTRAPS, CANDIDATE, GS_CANDIDATE, interval
from .suite import ATTACKS, FAMILY, GS_FOCUS, QUERY, origin, size


def renders(method):
    m = origin(method)
    if m == CANDIDATE:
        return 5
    if FAMILY[m] == "semantic":
        return int(m.removeprefix("semantic"))
    if FAMILY[m] in ("pilot", "pilotgs", "seal", "tripwire") or m.endswith("_s"):
        return 2
    return 1


def time_summary(values):
    if not values:
        return None
    if not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError("Invalid batch cost")
    return float(np.mean(values) / BATCH)


def cost_rows(study, meta):
    for m, data in study.items():
        family = FAMILY[m]
        base = study[origin(m)]["runtime"]["test"]
        obs = data["runtime"]["test"]
        route = {"semantic": "rgb", "csguard": "vae_start", "fari": "vae_start"}.get(family, "ddim50")
        issued = []
        inversion, score, combined = [], [], []
        for src, row in zip(base, obs, strict=True):
            release = src["clean"]
            if "generate" in release:
                if family == "semantic":
                    issued.append(release["draw_seconds"] + release["select_seconds"])
                else:
                    issued.append(release["generate"])
            for task in QUERY:
                score.append(row[task]["read"])
                supplied = src[task]
                if "invert" in supplied:
                    inversion.append(supplied["invert"])
                if route == "ddim50" and "invert" in supplied:
                    combined.append(supplied["invert"] + row[task]["read"])
                if route == "rgb":
                    combined.append(row[task]["read"])
        memory = [p["bytes"] for p in meta["test_peak"][m]]
        yield {
            "method": m,
            "issuer": origin(m),
            "n": len(obs) * BATCH,
            "renders": renders(m),
            "time_route": route,
            "issue_timed_n": len(issued) * BATCH,
            "issue_s": time_summary(issued),
            "shared_inversion_timed_n": len(inversion) * BATCH,
            "shared_inversion_s": time_summary(inversion),
            "read_n": len(score) * BATCH,
            "read_s": time_summary(score),
            "read_clean_s": time_summary([r["clean"]["read"] for r in obs]),
            "verify_timed_n": len(combined) * BATCH,
            "verify_s": time_summary(combined),
            "verify_excludes_vae": int(route == "vae_start"),
            "unmarked_read_s": time_summary(
                [r["unmarked"]["read"] for r in data["runtime"]["null_test"]]
            ),
            "measured_wall_s": time_summary([r["wall"] for r in obs]),
            "peak_bytes": max(memory) if memory else None,
        }


def alignment_rows(study, unsigned):
    """Include every emitted image at each method's full and common paired sizes."""
    for m in ("unsigned", *study):
        rows = unsigned if m == "unsigned" else study[origin(m)]["quality"]
        for group in o.cohorts(size(m)):
            pos, keys = o.sources(group, size(m))
            clean_reference = np.array([unsigned[i, "clean"]["source"] for i in pos])
            for task in ("clean",) if m == "unsigned" else ("clean", *ATTACKS):
                source = np.array([rows[i, task]["source"] for i in pos])
                target = np.array([rows[i, task]["target"] for i in pos])
                image = np.array([rows[i, task]["clean_image"] for i in pos])
                delta = source - clean_reference if task == "clean" else target - source
                lo, hi = interval(delta, keys)
                yield {
                    "method": m,
                    "issuer": origin(m) if m != "unsigned" else m,
                    "cohort": group,
                    "task": task,
                    "n": len(pos),
                    "mean_source": float(source.mean()),
                    "mean_target": float(target.mean()),
                    "mean_clean_image": float(image.mean()),
                    "unsigned_mean_source": float(clean_reference.mean()),
                    "delta_definition": "source_minus_unsigned"
                    if task == "clean"
                    else "target_minus_source",
                    "mean_delta": float(delta.mean()),
                    "block_lo": lo,
                    "block_hi": hi,
                    "more_target_than_source": int(np.sum(target > source)),
                    "fraction_more_target": float(np.mean(target > source)),
                }


def tables(study, unsigned, header):
    full = header["group"] == "full"
    references = (GS_CANDIDATE, CANDIDATE) if CANDIDATE in study else (GS_CANDIDATE,)
    data = {k: [] for k in ("rates", "risks", "negative", "pairs", "blocks", "verdicts")}
    for mode in (*o.MODES, "ideal"):
        results = o.make_outcomes(study, mode)
        if not set(GS_FOCUS) <= results.keys():
            raise ValueError("Incomplete GS++ comparison")
        data["rates"].extend(o.observations(mode, results))
        data["risks"].extend(o.source_risks(mode, results))
        data["negative"].extend(o.negative(mode, results))
        for ref in references:
            if ref not in results:
                continue
            data["pairs"].extend(
                o.comparisons(mode, results, ref, descriptive=not full and ref == CANDIDATE)
            )
            data["blocks"].extend(o.by_block(mode, results, ref))
    for ref in references if full else (GS_CANDIDATE,):
        data["verdicts"].extend(o.verdicts(data["pairs"], data["negative"], study, ref))
    data["cost"] = list(cost_rows(study, header))
    if full:
        data["alignment"] = list(alignment_rows(study, unsigned))
    return data


def cell(value):
    if value is None:
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite value in table")
        return format(value, ".11g")
    return str(value)


def encode(rows):
    stream = io.StringIO(newline="")
    head = list(rows[0].keys())
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(head)
    for row in rows:
        if set(row) != set(head):
            raise ValueError("Inconsistent columns")
        w.writerow([cell(row[k]) for k in head])
    return stream.getvalue().encode("utf-8")


def canonical(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def report(directory, dest, *, verify_only=False):
    meta, study, unsigned = archive.read(directory)
    results = tables(study, unsigned, meta)
    files = {name + ".csv": encode(v) for name, v in results.items()}
    files["points.json"] = canonical({m: d["point"] for m, d in study.items()})
    summary = {
        "group": meta["group"],
        "signature": meta["signature"],
        "archive": meta["digest"],
        "alpha_per_family": ALPHA,
        "block_resamples": BOOTSTRAPS,
        "records": {k: len(v) for k, v in results.items()},
        "methods": {m: size(m) for m in study},
        "hashes": {k: hash_bytes(v) for k, v in files.items()},
    }
    files["summary.json"] = canonical(summary)
    if not verify_only:
        dest.mkdir(exist_ok=True, parents=True)
    for name, content in files.items():
        path = dest / name
        if not path.exists() and not verify_only:
            with path.open("xb") as f:
                f.write(content)
        if path.read_bytes().replace(b"\r\n", b"\n") != content:
            raise ValueError(f"Changed numerical table {path}")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    results = report(args.archive, args.output, verify_only=args.verify)
    print("verified", results["group"], results["archive"], results["records"])


if __name__ == "__main__":
    main()
