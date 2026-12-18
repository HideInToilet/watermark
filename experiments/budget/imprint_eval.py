"""Blind verification and paired accounting for the registered public-image Imprint-F study."""

from __future__ import annotations

import argparse
import gc
import math
import os
from collections import Counter
from pathlib import Path
from statistics import mean

from experiments.frontier.suite import load
from experiments.sd21.protocol import digest
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend

from . import engine, imprint, metrics, panel
from .calibrated import system_for
from .protocol import arm, lock
from .select import calibration


def sources(work, method, first, table):
    """Cross-check the picture given to the solver against two blinded evaluation streams."""
    _, covers, inputs = imprint.material(work, method, first)
    outputs, elapsed = imprint.restored(imprint.result_file(work, method, first), inputs)
    measures = imprint.quality(covers, outputs)
    stamp, variant = arm(method)
    rows = table["test"][first : first + 4]
    signed = engine.validate(
        load(engine.score_file(work / "test", method, first)), method, variant, rows, stamp
    )
    clean = signed["scores"][:4]
    if any(v["task"] != "clean" for v in clean) or inputs["source"] != [v["query"] for v in clean]:
        raise ValueError("Mismatched source images")
    jobs = []
    for j, (i, n) in enumerate(imprint.indices(first)):
        pos = n - n % 4
        batch = engine.validate(
            load(engine.score_file(work / "negative", method, pos)),
            method,
            variant,
            table["negative"][pos : pos + 4],
            stamp,
            null=True,
        )
        cover = batch["scores"][n - pos]
        if cover["position"] != n or inputs["cover"][j] != cover["query"]:
            raise ValueError("Mismatched cover images")
        if table["negative"][n]["key"] != rows[j]["key"]:
            raise ValueError("Cover and source must use the same issuer")
        jobs.append(
            {
                "position": i,
                "cover_position": n,
                "source": clean[j],
                "negative": cover,
                "quality": measures[j],
                "query": imprint.pixel_digest([outputs[j]])[0],
                "attack_seconds_per_image": elapsed / len(outputs),
            }
        )
    return outputs, jobs


def totals(entries):
    """Summarize all pairs without conditioning the primary result on a successful decode."""
    expected = [p for first in imprint.STARTS for p in imprint.indices(first)]
    if [(x["position"], x["cover_position"]) for x in entries] != expected:
        raise ValueError("Missing or misordered pairs")
    if any(len({x[k] for x in entries}) != len(expected) for k in ("source", "cover", "query")):
        raise ValueError("Repeated RGB observation")
    if any(
        not math.isfinite(x["psnr"])
        or not -1 <= x["ssim"] <= 1
        or x["psnr"] <= 0
        or x["attack_seconds_per_image"] <= 0
        or x["label"] not in ("W", "F", "U", "N")
        or (x["label"] == "W" and not x["decoded"])
        or (x["same_id"] and not x["decoded"])
        for x in entries
    ):
        raise ValueError("Invalid outcome, cover quality or identity")
    tally = Counter(x["label"] for x in entries)
    return {
        "n": len(entries),
        **{k: tally[k] for k in ("W", "F", "U", "N")},
        "decoded": sum(x["decoded"] for x in entries),
        "same_id": sum(x["same_id"] for x in entries),
        "accepted_same_id": sum(x["label"] == "W" and x["same_id"] for x in entries),
        "clean_pass": sum(x["clean_label"] == "W" for x in entries),
        "clean_and_forgery_pass": sum(x["clean_label"] == "W" and x["label"] == "W" for x in entries),
        "unmarked_pass": sum(x["cover_label"] == "W" for x in entries),
        "mean_psnr": mean(x["psnr"] for x in entries),
        "mean_ssim": mean(x["ssim"] for x in entries),
        "attack_seconds": sum(x["attack_seconds_per_image"] for x in entries),
    }


def audit(method, groups, readings, table):
    jobs = [j for _, block in groups for j in block]
    if [j["query"] for j in jobs] != [s["query"] for s in readings] or any(
        r["task"] != "imprint" for r in readings
    ):
        raise ValueError("Imprint verification used unexpected input")
    clean = [x["source"] for x in jobs]
    controls = [x["negative"] for x in jobs]
    signed = metrics.validate_labels(table["test"], method, clean + readings, "native")
    if signed != metrics.validate_labels(table["test"], method, clean + readings, "matched"):
        raise ValueError("Different operating points must be reported separately")
    null = metrics.validate_labels(table["negative"], method, controls, "native")
    entries = []
    for x, r in zip(jobs, readings, strict=True):
        i, n = x["position"], x["cover_position"]
        if i != r["position"] or r["query"] in (x["source"]["query"], x["negative"]["query"]):
            raise ValueError("Unpaired or unchanged picture")
        label, same = signed[i, "imprint"]
        entries.append(
            {
                "position": i,
                "cover_position": n,
                "source": x["source"]["query"],
                "cover": x["negative"]["query"],
                "query": r["query"],
                "clean_label": signed[i, "clean"][0],
                "cover_label": null[n, "unmarked"][0],
                "label": label,
                "decoded": r["raw"]["index_hat"] is not None,
                "same_id": bool(same),
                **x["quality"],
                "attack_seconds_per_image": x["attack_seconds_per_image"],
            }
        )
    return {"rows": entries, "summary": totals(entries), "evidence": digest(readings)}


def score(method, groups, table):
    backend = LiteBackend(Assets.from_env())
    system = system_for(method, backend, arm(method)[1])
    observations = []
    for images, group in groups:
        rows = [table["test"][x["position"]] for x in group]
        keys = [engine.master(method, row) for row in rows]
        paths, raw = system.read(images, keys)
        observations += engine.observations(rows, "imprint", images, paths, raw)
    return observations


def run(work, wait, verify):
    plan = imprint.plan()
    if load(work / "imprint/plan.json") != plan or not calibration(work)["within_cap"]:
        raise ValueError("The registered calibration and solver must be unchanged")
    table = panel.public()
    material = {m: [sources(work, m, i, table) for i in imprint.STARTS] for m in imprint.METHODS}
    paths = {m: work / f"imprint/{m}.json.gz" for m in material}
    if not verify and any(not p.exists() for p in paths.values()):
        engine.ready(wait)
        import torch

        for method, path in paths.items():
            if path.exists():
                continue
            observations = score(method, material[method], table)
            lock(path, {"plan": digest(plan), "arm": arm(method)[0], "scores": observations})
            gc.collect()
            torch.cuda.empty_cache()
    result = {"plan": digest(plan), "methods": {}}
    reference = None
    for method, path in paths.items():
        data = load(path)
        if data["plan"] != digest(plan) or data["arm"] != arm(method)[0]:
            raise ValueError("Inconsistent solver or method")
        item = audit(method, material[method], data["scores"], table)
        paired = [x["cover"] for x in item["rows"]]
        if reference is not None and paired != reference:
            raise ValueError("Mismatched covers across methods")
        reference = paired
        result["methods"][method] = item
        print(method, item["summary"], flush=True)
    dest = work / "imprint/paired.json"
    if verify and load(dest) != result:
        raise ValueError("The paired summary does not reproduce")
    lock(dest, result)
    print("verified paired Imprint-F", digest(result), flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("--wait", type=int, default=0)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    run(args.work, args.wait, args.verify)


if __name__ == "__main__":
    main()
