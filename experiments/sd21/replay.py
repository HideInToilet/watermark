"""Rebuild the evidence tables from blind measurements, without images or model inference."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import Counter
from io import StringIO
from pathlib import Path

import numpy as np

from experiments.coverage import counts
from experiments.serialization import comparison
from pilotbind.blind import Observation
from pilotbind.channel import INSTANCE, WEIGHTS
from pilotbind.decision import F, N, Policy, U, W, decide, path_distance, pilot_failure

from .archive import ACQUISITION, ARCHIVE, HOME, PIN, equivalent, read_study, require
from .calibrate import fit
from .controls import DRAWS, RANDOM_SEED, audit
from .protocol import (
    ARMS,
    CHUNKS,
    EDITS,
    GROUPS,
    NULL_HASH,
    REPROMPT,
    SOURCE_HASH,
    hash_bytes,
    source_index,
)

SYMBOL = {W: "W", F: "F", U: "U", N: "N"}
VARIANTS = ("content", "content_pc", "content_path", "integrated", "nominal")
BUCKETS = {"clean": ("clean",), "edits": EDITS, "regen06": ("regen06",), **{c: (c,) for c in REPROMPT}}


def classify(row, policy, nominal):
    """Call the verifier before attaching any index, truth or group label."""
    obs = Observation.parse(row["observation"])
    decisions = {
        "content": decide(obs, policy, use_pc=False, use_path=False),
        "content_pc": decide(obs, policy, use_path=False),
        "content_path": decide(obs, policy, use_pc=False),
        "integrated": decide(obs, policy),
        "nominal": decide(obs, nominal),
    }
    require(decisions["integrated"].accepted == decisions["nominal"].accepted, "Acceptance changed")
    require(
        decisions["integrated"].accepted
        == (decisions["content_path"].accepted and decisions["content_pc"].accepted),
        "Gates are inconsistent",
    )
    weights = INSTANCE if policy.instance_only else WEIGHTS
    r = obs.reading
    ref = row["audit"]
    angles = dict(ref["angles"])
    angles["pooled"] = sum(weights[k] * angles[k] for k in weights)
    correct = obs.index == source_index(row["position"])
    columns = {
        k: row[k] for k in ("group", "block", "position", "uid", "condition", "arm", "query_hash")
    }
    columns.update({k: SYMBOL[v.verdict] for k, v in decisions.items()})
    columns.update(
        reason=decisions["integrated"].reason,
        nominal_reason=decisions["nominal"].reason,
        status=obs.status,
        index=obs.index,
        expected_index=source_index(row["position"]),
        correct_index=correct,
        scoreable=correct and obs.status == "decoded",
        pilot_pass=obs.status == "decoded" and pilot_failure(r) is None,
        information=r.information if r else None,
        pc_cos=obs.pc["cos"] if obs.pc else None,
        pc_bits=obs.pc["bits"] if obs.pc else None,
        distance=path_distance(obs.path.direction(), policy.center) if obs.path else None,
        late=obs.path.late if obs.path else None,
        wrong_key_sign=ref.get("wrong_key_sign"),
    )
    for key in ("pooled", *WEIGHTS):
        valid = bool(r and key in r.scores)
        columns[f"score_{key}"] = r.scores[key] if valid else None
        columns[f"label_{key}"] = angles.get(key)
        columns[f"se0_{key}"] = r.se(key, 0.0) if valid else None
        columns[f"se_{key}"] = r.se(key, angles[key]) if valid else None
    return columns


def states(rows, variant="integrated"):
    values = Counter(r[variant] for r in rows)
    result = {k: values[k] for k in SYMBOL.values()}
    require(sum(result.values()) == len(rows), "Lost verdict")
    return {"n": len(rows), **result}


def summary(rows):
    clean = [r for r in rows if r["condition"] == "clean"]
    return {
        "states": {name: states(rows, name) for name in VARIANTS},
        "reasons": dict(Counter(r["reason"] for r in rows)),
        "status": dict(Counter(r["status"] for r in rows)),
        "correct_index": sum(r["correct_index"] for r in rows),
        "wrong_index": sum(r["index"] is not None and not r["correct_index"] for r in rows),
        "eligible_scores": sum(r["scoreable"] for r in rows),
        "pilot_pass": sum(r["pilot_pass"] for r in rows),
        "wrong_key_sign": {"n": len(clean), "detected": sum(r["wrong_key_sign"] for r in clean)},
    }


def coverage(rows, arm):
    result = {}
    for k in ("pooled", *(INSTANCE if arm == "instance" else WEIGHTS)):
        values = [
            (r[f"score_{k}"] - r[f"label_{k}"], r[f"se0_{k}"], r[f"se_{k}"])
            for r in rows
            if r["scoreable"]
        ]
        result[k] = counts(values)
    return result


def paired(left, right):
    """Preserve all repeated views and the original four shared-key blocks."""
    index = lambda r: (r["block"], r["position"], r["condition"])
    require([index(r) for r in left] == [index(r) for r in right], "Unmatched observations")
    labels = np.array([r["block"] for r in left])
    sources = np.array([r["position"] for r in left])
    groups = sorted(set(labels))
    require(len(groups) == 4, "Expected four test keys")
    resamples = np.array(list(itertools.product(range(4), repeat=4)))
    result = {}
    for symbol in ("W", "F"):
        d = np.array(
            [
                int(a["integrated"] == symbol) - int(b["integrated"] == symbol)
                for a, b in zip(left, right, strict=True)
            ]
        )
        key_counts = np.array([int(np.sum(d[labels == group])) for group in groups])
        sizes = np.array([int(np.sum(labels == group)) for group in groups])
        sample = key_counts[resamples].sum(axis=1) / sizes[resamples].sum(axis=1)
        per_source = np.array([int(np.sum(d[sources == s])) for s in sorted(set(sources))])
        result[symbol] = {
            "difference": float(d.mean()),
            "numerator": int(d.sum()),
            "n": len(d),
            "key_differences": key_counts.tolist(),
            "key_sizes": sizes.tolist(),
            "source_positive": int(sum(per_source > 0)),
            "source_tied": int(sum(per_source == 0)),
            "source_negative": int(sum(per_source < 0)),
            "per_source": per_source.tolist(),
            "resamples": len(sample),
            "sensitivity": np.quantile(sample, [0.025, 0.975]).tolist(),
        }
    return result


def analyze(rows, policy, nominal):
    scored = [classify(r, policy, nominal) for r in rows]
    result = {
        "calibration_digest": policy.calibration_digest,
        "thresholds": {
            k: v
            for k, v in policy.to_dict().items()
            if k not in ("center", "calibration_digest", "version", "instance_only")
        },
    }
    for group in CHUNKS:
        panel = [r for r in scored if r["group"] == group]
        conditions = {c: (c,) for c in GROUPS[group]}
        conditions.update(edits=tuple(k for k in EDITS if k in GROUPS[group]), all=GROUPS[group])
        result[group] = {}
        for name, conds in conditions.items():
            part = [r for r in panel if r["condition"] in conds]
            cell = summary(part)
            if name in (*BUCKETS, "all"):
                cell["coverage"] = coverage(part, part[0]["arm"])
            result[group][name] = cell
        clean = [
            r["audit"]["geometry"] for r in rows if r["condition"] == "clean" and r["group"] == group
        ]
        result[group]["geometry_mean"] = {k: float(np.mean([g[k] for g in clean])) for k in clean[0]}
    return result, scored


def as_json(doc):
    return (
        json.dumps(doc, indent=2, allow_nan=False, ensure_ascii=False, sort_keys=True) + "\n"
    ).encode()


def as_csv(rows):
    f = StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode()


def compute(folder=ARCHIVE, pin=PIN):
    records, nominal, natural = read_study(folder, pin)
    summary_doc = {
        "acquisition": ACQUISITION if pin == PIN else None,
        "code_sha256": pin,
        "manifest": SOURCE_HASH,
        "natural_manifest": NULL_HASH,
        "natural": {
            "n": len(natural),
            **{s: sum(r["verdict"] == v for r in natural) for v, s in SYMBOL.items()},
        },
        "arms": {},
    }
    scored = {}
    controls = {"seed": RANDOM_SEED, "draws": DRAWS, "arms": {}}
    for arm in ARMS:
        cal = [r for r in records[arm] if r["group"] == "calibration"]
        policy = fit(cal, arm)
        if arm == "main" and pin == PIN:
            equivalent(policy, Policy.load(HOME / "evidence" / "pilot-policy.json"))
        summary_doc["arms"][arm], scored[arm] = analyze(
            records[arm], policy, fit(cal, arm, escalation=False)
        )
        controls["arms"][arm] = audit(records[arm], policy)
        if pin == PIN:
            equivalent(nominal[arm], fit(cal, arm, escalation=False))
    summary_doc["paired"] = {
        k: paired(
            *([r for r in scored[a] if r["group"] == "test" and r["condition"] in cond] for a in ARMS)
        )
        for k, cond in BUCKETS.items()
    }
    table = [r for a in ARMS for r in scored[a]]
    require(len(table) == 764, "Incomplete study")
    raw = {
        p.name: hash_bytes(
            p.read_bytes() if p.suffix == ".gz" else p.read_bytes().replace(b"\r\n", b"\n")
        )
        for p in sorted(folder.iterdir())
        if p.name.endswith(".json.gz") or p.name in ("main.json", "instance.json")
    }
    return {
        "summary.json": as_json(summary_doc),
        "controls.json": as_json(controls),
        "queries.csv": as_csv(table),
        "receipts.json": as_json(raw),
    }


def publish(outputs, destination, check):
    if not check:
        destination.mkdir(exist_ok=True, parents=True)
    for name, data in outputs.items():
        path = destination / name
        if check:
            status = comparison(name, path.read_bytes(), data)
        else:
            path.write_bytes(data)
            status = "written"
        print(name, status, len(data), hash_bytes(data)[:16])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--code-pin", default=PIN)
    parser.add_argument("--out", type=Path, default=ARCHIVE.parent)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    publish(compute(args.input, args.code_pin), args.out, args.check)


if __name__ == "__main__":
    main()
