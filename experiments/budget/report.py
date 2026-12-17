"""Regenerate the paired estimates and timings from numeric evidence only."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.frontier.inference import BOOTSTRAPS, clopper, holm, interval, paired, resamples
from experiments.frontier.report import canonical, encode
from experiments.frontier.suite import ATTACKS, QUERY
from experiments.sd21.protocol import hash_bytes

from . import archive
from .engine import CONDITIONS
from .metrics import LOWER, MODES, SCALES, labels
from .panel import public
from .protocol import CANDIDATE, EXTERNAL, PRIMARY, SECONDARY, arm

STRATA = ("test", "negative")


def estimates(values, keys, scale=1):
    n = len(values)
    k = int(sum(values))
    lo, hi = interval(values, keys, scale)
    a, b = clopper(k, n) if scale == 1 else (None, None)
    return {
        "sources": n,
        "hits": k,
        "total": n * scale,
        "rate": k / (n * scale),
        "block_lo": lo,
        "block_hi": hi,
        "binomial_lo": a,
        "binomial_hi": b,
    }


def decisions(method, mode, tags, rows, *, null):
    """Export verdicts and ID equality only, never the issuer key or actual IDs."""
    tasks = ("unmarked",) if null else CONDITIONS
    for i, row in enumerate(rows):
        values = {
            "method": method,
            "mode": mode,
            "position": i,
            "block": row["key"],
            "dataset": row["dataset"],
            **{t: tags[i, t][0] for t in tasks},
        }
        if not null:
            values.update({"id_" + t: tags[i, t][1] for t in QUERY})
        yield values


def summarize(data, *, primary=False):
    """One vector per source. Edits and rewrites stay paired within an image."""
    rates, verdicts, blocks = [], [], []
    vectors = {}
    ledger = {t + "_decisions": [] for t in STRATA}
    for part in STRATA:
        rows = public()[part]
        null = part == "negative"
        keys = np.array([r["key"] for r in rows])
        source = np.array([r["dataset"] for r in rows])
        stratified = {"all": np.full(len(rows), True), **{s: source == s for s in sorted(set(source))}}
        for m in archive.scope(primary):
            for mode in MODES:
                tags, counts = labels(rows, m, data[m][part], mode, null=null)
                vectors.setdefault((m, mode), {}).update(counts)
                ledger[part + "_decisions"].extend(decisions(m, mode, tags, rows, null=null))
                for t, values in counts.items():
                    basic = {"method": m, "mode": mode, "metric": t}
                    scale = SCALES[t]
                    for cohort, mask in stratified.items():
                        rates.append(
                            {
                                **basic,
                                "stratum": cohort,
                                "lower_better": int(t in LOWER),
                                **estimates(values[mask], keys[mask], scale),
                            }
                        )
                    for key in sorted(set(keys)):
                        a = values[keys == key]
                        blocks.append(
                            {**basic, "key": str(key), "hits": int(a.sum()), "total": len(a) * scale}
                        )
                for t in ("unmarked",) if null else CONDITIONS:
                    answers = [tags[i, t] for i in range(len(rows))]
                    defined = answers[0][1] is not None
                    accepted = [v for c, v in answers if c == "W"]
                    dist = Counter(c for c, _ in answers)
                    verdicts.append(
                        {
                            "method": m,
                            "mode": mode,
                            "query": t,
                            "total": len(answers),
                            **{k: dist[k] for k in "WFUN"},
                            "decoded_correct": sum(v for _, v in answers) if defined else None,
                            "accepted_correct": sum(accepted) if defined else None,
                            "accepted_wrong_id": len(accepted) - sum(accepted) if defined else None,
                        }
                    )
    return vectors, {"rates": rates, "verdicts": verdicts, "blocks": blocks, **ledger}


def comparisons(vectors, keys, *, primary=False):
    result = []
    for mode in MODES:
        for m in archive.scope(primary):
            if m == CANDIDATE:
                continue
            for t, scale in SCALES.items():
                row = paired(
                    vectors[CANDIDATE, mode][t],
                    vectors[m, mode][t],
                    keys["negative" if t == "unmarked" else "test"],
                    scale,
                    lower=t in LOWER,
                )
                family = "descriptive"
                if mode == "matched" and m in EXTERNAL:
                    if t == PRIMARY:
                        family = "primary"
                    elif t in SECONDARY:
                        family = "secondary"
                result.append(
                    {
                        "comparator": m,
                        "mode": mode,
                        "metric": t,
                        "family": family,
                        **row,
                        "key_p_holm": None,
                    }
                )
    for name, size in (("primary", 3), ("secondary", 12)):
        active = [r for r in result if r["family"] == name]
        if len(active) != size:
            raise ValueError("Wrong size of multiplicity family")
        values = holm([r["key_p"] for r in active])
        for r, value in zip(active, values, strict=True):
            r["key_p_holm"] = float(value)
    return result


def signed_times(method, records, *, variant=None):
    if method == CANDIDATE or variant is not None:
        v = arm(method)[1] if variant is None else variant
        previews = len(v.recipe.previews)
        guided = v.recipe.steps
        invert = v.steps
        check = v.guard
    else:
        previews = 4 if method == "pilotbind" else 1
        guided = 50 * (1 + previews)
        invert = 50
        check = method in ("pilotbind", "pilotbind_2p")
    issue = [d["runtime"]["clean"]["render"] / 4 for d in records]
    read = [d["runtime"][t]["verify"] / 4 for d in records for t in QUERY]
    clean = [d["runtime"]["clean"]["verify"] / 4 for d in records]
    raw = [s["raw"] for d in records for s in d["scores"] if s["task"] in QUERY]
    check_rate = mean(int("pc" in r) for r in raw)
    return {
        "method": method,
        "n": len(issue) * 4,
        "n_verifications": len(read) * 4,
        "previews": previews,
        "guided_steps": guided,
        "inversion_steps": invert,
        "max_verify_steps": invert + 10 * int(check),
        "fraction_purified": check_rate,
        "mean_verify_steps": invert + 10 * check_rate,
        "issue_s": mean(issue),
        "issue_median_s": median(issue),
        "verify_s": mean(read),
        "verify_median_s": median(read),
        "clean_verify_s": mean(clean),
        "combined_s": mean(issue) + mean(read),
        "combined_clean_s": mean(issue) + mean(clean),
        "devices": len({d["device"]["gpu"] for d in records}),
    }


def per_card(records, *, primary=False):
    rows = []
    for batch in (1, 4):
        entry = records[str(batch)]
        for m in archive.scope(primary):
            runs = entry["runs"][m]
            grouped = [r["observations"] for r in runs]
            for label, data in (
                ("forward", grouped[0]),
                ("reverse", grouped[1]),
                ("pooled", grouped[0] + grouped[1]),
            ):
                draw = [row["issue"] / batch for row in data]
                verify = [row["verify"] / batch for row in data]
                rows.append(
                    {
                        "method": m,
                        "batch": batch,
                        "order": label,
                        "gpu": entry["card"]["model"],
                        "n": len(draw) * batch,
                        "issue_s": mean(draw),
                        "clean_verify_s": mean(verify),
                        "issue_median_s": median(draw),
                        "clean_verify_median_s": median(verify),
                        "combined_clean_s": mean(draw) + mean(verify),
                        "issue_peak_gib": max(v["issue_peak"] for v in data) / 2**30,
                        "verify_peak_gib": max(v["verify_peak"] for v in data) / 2**30,
                    }
                )
    return rows


def alignment(data, vectors, keys, *, primary=False):
    scores = {}
    for m in (*archive.scope(primary), "unsigned"):
        rows = data[m] if m == "unsigned" else data[m]["quality"]
        values = [z for r in rows for z in r["points"]]
        for task in ("clean",) if m == "unsigned" else ("clean", *ATTACKS):
            group = [z for z in values if z["task"] == task]
            if [z["position"] for z in group] != list(range(len(keys))):
                raise ValueError("Unexpected quality order")
            for label in ("source", "target", "clean_image"):
                scores[m, task, label] = np.array([z[label] for z in group], float)
    quality = []
    subset = []
    for (m, t, metric), v in scores.items():
        lo, hi = interval(v, keys)
        diff = scores[CANDIDATE, t, metric] - v
        a, b = interval(diff, keys)
        quality.append(
            {
                "method": m,
                "query": t,
                "metric": metric,
                "n": len(v),
                "mean": float(v.mean()),
                "lo": lo,
                "hi": hi,
                "lite_minus_method": float(diff.mean()),
                "diff_lo": a,
                "diff_hi": b,
            }
        )
    for t in ATTACKS:
        for m in archive.scope(primary):
            target = scores[m, t, "target"] > scores[m, t, "source"]
            for mode in MODES:
                yes = vectors[m, mode][t]
                subset.append(
                    {
                        "method": m,
                        "mode": mode,
                        "query": t,
                        "n": len(yes),
                        "closer_to_target": int(target.sum()),
                        "accepted_among_closer": int(yes[target].sum()),
                        "accepted_among_others": int(yes[~target].sum()),
                    }
                )
    return {"alignment": quality, "target_preference": subset}


def measurements(data, *, primary=False):
    """Provide paired numerical inputs for checking times and image-text alignment."""
    devices = archive.devices(data, primary=primary)
    timed = []
    bench = []
    scores = []
    for m in archive.scope(primary):
        for item in data[m]["test"]:
            timing = item["runtime"]
            timed.append(
                {
                    "method": m,
                    "first": item["first"],
                    "card": devices[item["device"]["gpu"]],
                    "issue_s": timing["clean"]["render"] / 4,
                    **{t + "_s": timing[t]["verify"] / 4 for t in QUERY},
                }
            )
        for batch in (1, 4):
            for order, trial in zip(
                ("forward", "reverse"), data["timing"][str(batch)]["runs"][m], strict=True
            ):
                for row in trial["observations"]:
                    bench.append(
                        {
                            "method": m,
                            "batch": batch,
                            "order": order,
                            "first": row["first"],
                            "issue_s": row["issue"] / batch,
                            "clean_verify_s": row["verify"] / batch,
                            "issue_bytes": row["issue_peak"],
                            "verify_bytes": row["verify_peak"],
                        }
                    )
    for m in (*archive.scope(primary), "unsigned"):
        entries = data[m] if m == "unsigned" else data[m]["quality"]
        for d in entries:
            for q in d["points"]:
                scores.append(
                    {
                        "method": m,
                        **{k: q[k] for k in ("position", "task", "source", "target", "clean_image")},
                    }
                )
    return {"batches": timed, "benchmark_batches": bench, "clip": scores}


def cost_pairs(batches, *, primary=False):
    return paired_costs(batches, archive.scope(primary), CANDIDATE)


def paired_costs(batches, methods, candidate):
    """Descriptive cost ratios resampled on the same 25 key blocks for all arms."""
    if len(set(methods)) != len(methods) or candidate not in methods or len(methods) < 2:
        raise ValueError("Invalid paired methods")
    cards = None
    values = {}
    for method in methods:
        g = [r for r in batches if r["method"] == method]
        if [v["first"] for v in g] != list(range(0, 500, 4)):
            raise ValueError("Expected 125 ordered paired batches per method")
        devices = np.array([v["card"] for v in g])
        if cards is not None and not np.array_equal(cards, devices):
            raise ValueError("Cannot compare timings on mismatched devices")
        cards = devices
        issue = np.array([v["issue_s"] for v in g])
        check = np.array([mean(v[t + "_s"] for t in QUERY) for v in g])
        for measure, x in (("issue", issue), ("verify", check), ("combined", issue + check)):
            if not np.all(np.isfinite(x) & (x > 0)):
                raise ValueError("Invalid per-image time")
            values[method, measure] = x
    results = []
    draws = resamples(25)
    for m in methods:
        if m == candidate:
            continue
        for measure in ("issue", "verify", "combined"):
            x = values[candidate, measure]
            ref = values[m, measure]
            by_card = [1 - x[cards == c].mean() / ref[cards == c].mean() for c in sorted(set(cards))]
            samples = draws @ np.stack([v.reshape(25, 5).mean(axis=1) for v in (x, ref)], axis=1)
            lo, hi = np.quantile(1 - samples[:, 0] / samples[:, 1], [0.025, 0.975])
            results.append(
                {
                    "comparator": m,
                    "operation": measure,
                    "n": 500,
                    "lite_s": float(x.mean()),
                    "reference_s": float(ref.mean()),
                    "saved_s": float((ref - x).mean()),
                    "fraction_saved": float(1 - x.mean() / ref.mean()),
                    "fraction_lo": float(lo),
                    "fraction_hi": float(hi),
                    "min_by_card": float(min(by_card)),
                    "max_by_card": float(max(by_card)),
                    "faster_batches": int((x < ref).sum()),
                    "batches": len(x),
                }
            )
    return results


def rows(data, *, primary=False):
    vectors, results = summarize(data, primary=primary)
    keys = {k: [r["key"] for r in public()[k]] for k in STRATA}
    results["pairs"] = comparisons(vectors, keys, primary=primary)
    results["timing"] = [signed_times(m, data[m]["test"]) for m in archive.scope(primary)]
    results["benchmark"] = per_card(data["timing"], primary=primary)
    results.update(alignment(data, vectors, keys["test"], primary=primary))
    results.update(measurements(data, primary=primary))
    results["paired_costs"] = cost_pairs(results["batches"], primary=primary)
    return results


def report(folder, dest, *, verify=False, primary=False):
    data = archive.read(folder, primary=primary)
    tables = rows(data, primary=primary)
    outputs = {k + ".csv": encode(v) for k, v in tables.items()}
    summary = {
        "evidence": archive.index(data)["digest"],
        "bootstraps": BOOTSTRAPS,
        "records": {k: len(v) for k, v in tables.items()},
        "hashes": {k: hash_bytes(v) for k, v in outputs.items()},
    }
    outputs["summary.json"] = canonical(summary)
    if not verify:
        dest.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        path = dest / name
        if not verify and not path.exists():
            with path.open("xb") as f:
                f.write(content)
        if path.read_bytes().replace(b"\r\n", b"\n") != content:
            raise ValueError(f"Changed numeric table {name}")
    return summary


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--primary", action="store_true")
    args = cli.parse_args()
    summary = report(args.folder, args.dest, verify=args.verify, primary=args.primary)
    print("verified", summary["evidence"], summary["records"])


if __name__ == "__main__":
    main()
