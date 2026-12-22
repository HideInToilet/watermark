"""Recompute the complete paired results using anonymous scores, IDs and pixel hashes."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict

import numpy as np
from experiments.paired21 import paired_analysis as a
from experiments.score_completion import audit
from experiments.visual_quality.numerical import clip_delta


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(name, root=a.ROOT):
    return json.loads((root / name).read_bytes())


def accepted(m, row, mode):
    if mode == "common":
        score = row["score50"]
        return score is not None and score >= a.CUTOFF[m]
    if mode == "native":
        return row["native"] == "W"
    raise ValueError("Unrecognized rule")


def same(left, right):
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(same(v, right[k]) for k, v in left.items())
        )
    if isinstance(left, list):
        return (
            isinstance(right, list)
            and len(left) == len(right)
            and all(same(x, y) for x, y in zip(left, right))
        )
    if isinstance(left, float):
        return isinstance(right, (float, int)) and math.isclose(
            left, right, rel_tol=1e-10, abs_tol=1e-12
        )
    return left == right


def lower_bound(d, alpha=0.05):
    values = np.asarray(d, dtype=float)
    if (
        values.ndim != 1
        or values.size == 0
        or not np.all(np.isfinite(values))
        or np.max(np.abs(values)) > 1
        or not 0.0 < alpha < 1.0
    ):
        raise ValueError("Expected bounded cluster differences")
    if np.any(values == -1):
        return -1.0
    return math.expm1((sum(math.log1p(float(v)) for v in values) + math.log(alpha)) / len(values))


def envelope(rows):
    by = a.count_arrays(rows, "common", range(a.N))
    lite = by[a.LITE]["joint"].astype(int)
    target = int(lite.sum())
    answer = {}
    for m in a.METHODS:
        data = [
            tuple([rows[m, i, t]["score50"] for t in tasks] for tasks in (a.BENIGN, a.REWRITE))
            for i in range(a.N)
        ]
        results = {}
        for free in (False, True):

            def solve(part, favorable=free, method=m):
                return audit(part, a.CUTOFF[method], min(target, len(part)), favorable=favorable)

            whole = solve(data)
            per = [solve(data[i : i + a.BLOCK]).best_success for i in range(0, a.N, a.BLOCK)]
            single = sum(solve([item]).best_success for item in data)
            check(whole.best_success <= sum(per) <= single, "Invalid nesting of threshold optima")
            if not free:
                check(whole.fixed_success == int(by[m]["joint"].sum()), "Frozen threshold mismatch")
            results["perfect_missing" if free else "missing_rejects"] = dict(
                global_threshold=asdict(whole), per_key=per, per_key_total=sum(per), per_source=single
            )
            if m == a.TRIP and not free:
                d = (lite.reshape(-1, a.BLOCK).sum(1) - np.asarray(per)) / a.BLOCK
                results["frozen_lite_minus_per_key"] = dict(
                    difference=float(d.mean()), lower95_independent=lower_bound(d)
                )
        answer[m] = results
    return answer


def ceiling(normal, rewrites, null, limit):
    """Maximum normal retention allowing at most limit rewrite passes and zero null passes."""
    if not 0 <= limit <= len(rewrites):
        raise ValueError("Invalid rewrite allowance")
    scores = sorted((x for x in rewrites if x is not None), reverse=True)
    boundary = max((x for x in null if x is not None), default=-math.inf)
    if len(scores) > limit:
        boundary = max(boundary, scores[limit])
    return sum(x is not None and x > boundary for x in normal)


def diagnostics(rows):
    values = a.count_arrays(rows, "common", range(a.N))
    allowance = int(values[a.LITE]["rewrite_total"].sum())
    paired = np.logical_and.reduce([values[m]["present"][:, :8].all(1) for m in a.METHODS])
    result = dict(allowance=allowance, complete=int(paired.sum()))
    for m in a.METHODS:
        x = values[m]

        def scores(tasks, method=m):
            return [rows[method, i, t]["score50"] for i in range(a.N) for t in tasks]

        max_normal = ceiling(scores(a.BENIGN), scores(a.REWRITE), scores(a.CONTROLS), allowance)
        joint = x["joint"]
        # Under strict traceability, failures with a correct ordinary decision can still lose attribution.
        result[m] = dict(
            ceiling=max_normal,
            complete_joint=int((joint & paired).sum()),
            joint_missing_id=int((joint & ~x["all_id"]).sum()),
            joint_id_but_missing_score=int((joint & x["all_id"] & ~x["strict"]).sum()),
            common_fail_normal_only=int((~x["keep"] & x["reject"]).sum()),
            common_fail_rewrite_only=int((x["keep"] & ~x["reject"]).sum()),
            common_fail_both=int((~x["keep"] & ~x["reject"]).sum()),
        )
    return result


def alignment(rows, align):
    d = {(r["method"], r["position"], r["task"]): r for r in align}
    expected = {(m, i, t) for m in a.METHODS for i in range(a.N) for t in ("clean", *a.REWRITE)}
    check(set(d) == expected and len(d) == len(align), "Missing alignment observations")
    for key, r in d.items():
        check(
            r["image"] == rows[key]["image"]
            and all(abs(r[k]) <= 1.0001 for k in ("source", "target", "clean_image")),
            "Changed aligned image or invalid cosine",
        )
        if key[2] == "clean":
            check(abs(r["clean_image"] - 1) < 0.001, "Self-alignment error")
    stats = {}
    for t in a.REWRITE:
        raw = {}
        for m in a.METHODS:
            raw[m] = {}
            for k in ("source", "target", "clean_image"):
                raw[m][k] = float(np.mean([d[m, i, t][k] for i in range(a.N)]))
            raw[m]["target_above_source"] = sum(
                d[m, i, t]["target"] > d[m, i, t]["source"] for i in range(a.N)
            )
            raw[m]["target_gain"] = sum(
                d[m, i, t]["target"] > d[m, i, "clean"]["target"] for i in range(a.N)
            )
        subsets = {}
        for cond in ("target_above_source", "target_gain", "both"):
            idx = []
            for i in range(a.N):
                above = all(d[m, i, t]["target"] > d[m, i, t]["source"] for m in a.METHODS)
                gain = all(d[m, i, t]["target"] > d[m, i, "clean"]["target"] for m in a.METHODS)
                if dict(target_above_source=above, target_gain=gain, both=gain and above)[cond]:
                    idx.append(i)
            subsets[cond] = dict(
                n=len(idx),
                accepted={
                    mode: {m: sum(accepted(m, rows[m, i, t], mode) for i in idx) for m in a.METHODS}
                    for mode in ("common", "native")
                },
            )
        stats[t] = dict(means=raw, paired_diagnostics=subsets)
    return stats


def quality(root):
    q = read("quality.json", root)
    c = {m: np.asarray(x) for m, x in read("cosines.json", root).items()}
    check(
        set(c) == {*a.METHODS, "unsigned"} and all(x.shape == (a.N,) for x in c.values()),
        "CLIP panel mismatch",
    )
    for label, idx in (
        ("all", np.arange(a.N)),
        ("coco", np.arange(0, a.N, 2)),
        ("sdp", np.arange(1, a.N, 2)),
    ):
        for m in c:
            observed = q[label][m]
            check(observed["n"] == len(idx), "Inconsistent n")
            check(
                same(clip_delta(c[m][idx], c["unsigned"][idx], idx // a.BLOCK), observed["alignment"]),
                "Unpaired CLIP",
            )
            for base in ("real", "unsigned"):
                if m == base:
                    continue
                fid = observed[base]["fid"]
                kid = observed[base]["kid"]
                check(
                    math.isfinite(fid) and fid >= 0 and math.isfinite(kid), "Invalid distribution metric"
                )
        check(
            same(clip_delta(c[a.LITE][idx], c[a.TRIP][idx], idx // a.BLOCK), q[label]["paired_clip"]),
            "CLIP mismatch",
        )
    return q


def impact(rows, root):
    proto = read("impact_protocol.json", root)
    positions = proto["positions"]
    check(
        len(positions) == len({i // a.BLOCK for i in positions}) == 24
        and proto["steps"] == 151
        and sum(i % 2 for i in positions) == 12,
        "Unexpected Imprint-F schedule",
    )
    with gzip.open(root / "imprint.csv.gz", "rt", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        check(tuple(reader.fieldnames) == (*a.FIELDS, "psnr", "ssim"), "Imprint-F schema mismatch")
        raw = list(reader)
    forged = {(r["method"], int(r["position"])): r for r in raw}
    check(
        len(raw) == len(forged) == 48 and set(forged) == {(m, i) for m in a.METHODS for i in positions},
        "Missing paired Imprint-F output",
    )
    out = {"pairs": len(positions), "steps": 151}
    for m in a.METHODS:
        arm = [forged[m, i] for i in positions]
        for i, r in zip(positions, arm, strict=True):
            r["score50"] = float(r["score50"]) if r["score50"] else None
            check(r["task"] == "imprint" and r["native"] in ("W", "F", "N", "U"), "Wrong output")
            check(
                re.fullmatch("[a-f0-9]{64}", r["image"])
                and all(r["image"] != rows[m, i, t]["image"] for t in ("natural", "clean")),
                "Changed Imprint-F identity",
            )
            check(r["score50"] is None or math.isfinite(r["score50"]), "Bad score")
            check(math.isfinite(float(r["psnr"])) and -1 <= float(r["ssim"]) <= 1, "Invalid fidelity")
        out[m] = {k: float(np.mean([float(z[k]) for z in arm])) for k in ("psnr", "ssim")}
        out[m]["native_decisions"] = dict(Counter(r["native"] for r in arm))
        out[m]["valid_scores"] = sum(r["score50"] is not None for r in arm)
    for mode in ("common", "native"):
        result = {}
        for m in a.METHODS:
            ref = [int(accepted(m, rows[m, i, "clean"], mode)) for i in positions]
            cover = [int(accepted(m, rows[m, i, "natural"], mode)) for i in positions]
            query = [int(accepted(m, forged[m, i], mode)) for i in positions]
            joint = [x * (1 - y) * (1 - z) for x, y, z in zip(ref, cover, query, strict=True)]
            result[m] = dict(
                clean=sum(ref),
                natural=sum(cover),
                imprint=sum(query),
                joint=sum(joint),
                passing=[i for i, q in zip(positions, query, strict=True) if q],
            )
        diff = [
            int(i in result[a.LITE]["passing"]) - int(i in result[a.TRIP]["passing"]) for i in positions
        ]
        result["paired_two_sided"] = a.sign_test(diff)
        result["discordant"] = [diff.count(1), diff.count(-1)]
        out[mode] = result
    return out


def verify(root=a.ROOT):
    check(
        hashlib.sha256((root / "reader.json").read_bytes()).hexdigest()
        == read("envelope_protocol.json", root)["reader"],
        "Incorrect reader specification",
    )
    rows = a.load(root / "blind.csv.gz")
    for fname, actual in (
        ("paired.json", a.analyze(rows)),
        ("envelope.json", envelope(rows)),
        ("alignment_summary.json", alignment(rows, read("alignment.json", root))),
        ("imprint_summary.json", impact(rows, root)),
    ):
        check(same(actual, read(fname, root)), f"Reproduction failed for {fname}")
    quality(root)
    return diagnostics(rows)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))
