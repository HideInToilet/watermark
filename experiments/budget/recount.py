"""Check the exported CSV evidence without any image, classifier or third-party package."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean, median

LITE = "pilotbind_lite"
EXTERNAL = ("gspp_s", "tripwire_gspp", "seal")
COMPARATORS = (*EXTERNAL, "pilotbind", "pilotbind_2p")
METHODS = (*COMPARATORS, LITE)
POINTS = ("matched", "native")
EDIT = ("jpeg70", "blur3", "noise001", "median7", "resize05")
ATTACK = ("reprompt_sd21", "reprompt_sd15")
QUERY = ("clean", *EDIT, *ATTACK)
KINDS = ("unmarked", *QUERY, "wrong_key", "edits", "benign_all", "rewrites", "any_rewrite", "all_safe")
LOW = ("unmarked", "wrong_key", *ATTACK, "rewrites", "any_rewrite")
SECONDARY = ("clean", "edits", *ATTACK)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    return math.isclose(float(x), float(y), rel_tol=2e-9, abs_tol=2e-10)


def same_probability(x, y):
    return math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=0.0)


def load_csv(folder):
    manifest = json.loads((folder / "summary.json").read_bytes())
    result = {}
    for name, size in manifest["records"].items():
        require(name.isidentifier(), "Unexpected table")
        file = name + ".csv"
        raw = (folder / file).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == manifest["hashes"][file], file)
        records = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
        require(len(records) == size, file)
        result[name] = records
    return result


def exact(changes):
    """Count signed sums directly, grouping independent changes with equal magnitude."""
    values = list(map(int, changes))
    target = abs(sum(values))
    if not target:
        return Fraction(1)
    masses = Counter({0: 1})
    for v, n in Counter(abs(x) for x in values if x).items():
        nxt = Counter()
        for j in range(n + 1):
            delta = v * (n - 2 * j)
            mult = math.comb(n, j)
            for total, count in masses.items():
                nxt[total + delta] += count * mult
        masses = nxt
    return Fraction(sum(k for s, k in masses.items() if abs(s) >= target), sum(masses.values()))


def counts(row):
    if "unmarked" in row:
        return {"unmarked": int(row["unmarked"] == "W")}
    x = {t: int(row[t] == "W") for t in (*QUERY, "wrong_key")}
    x["edits"] = sum(x[t] for t in EDIT)
    x["rewrites"] = sum(x[t] for t in ATTACK)
    x["any_rewrite"] = int(x["rewrites"] > 0)
    x["benign_all"] = x["clean"] * int(x["edits"] == 5)
    x["all_safe"] = x["benign_all"] * (1 - x["any_rewrite"])
    return x


def scope(primary):
    return (*EXTERNAL, LITE) if primary else METHODS


def ledger(tables, *, primary=False):
    totals = defaultdict(list)
    verdicts = defaultdict(Counter)
    for null, filename in enumerate(("test_decisions", "negative_decisions")):
        seen = Counter()
        size = 1000 if null else 500
        for row in tables[filename]:
            m, mode, pos = row["method"], row["mode"], int(row["position"])
            require(
                (m in scope(primary) and mode in POINTS and pos == seen[m, mode]), "Position or method"
            )
            seen[m, mode] += 1
            key = pos % 25 if null else pos // 20
            dataset = ("natural" if pos < 500 else "train") if null else ("SDP" if pos % 2 else "val")
            require(
                row["block"] == f"budget-test-{key:02d}" and row["dataset"] == dataset,
                "Source assignment",
            )
            for t in ("unmarked",) if null else (*QUERY, "wrong_key"):
                c = row[t]
                require(c in {"W", "N", "U", "F"}, "Decision label")
                v = verdicts[m, mode, t]
                v[c] += 1
                if t in QUERY and m != "seal":
                    same = int(row["id_" + t])
                    require(same in (0, 1), "ID equality")
                    v["decoded_correct"] += same
                    v["accepted_correct"] += same * int(c == "W")
                    v["accepted_wrong_id"] += (1 - same) * int(c == "W")
            for metric, value in counts(row).items():
                totals[m, mode, metric].append((value, key, dataset))
        require(
            seen == Counter({(m, p): size for m in scope(primary) for p in POINTS}), "Incomplete panel"
        )
    remaining = set(verdicts)
    for v in tables["verdicts"]:
        k = v["method"], v["mode"], v["query"]
        remaining.remove(k)
        expected = verdicts[k]
        for field in set("WFUN") | set(expected):
            require(expected[field] == int(v[field]), f"Verdict mismatch {k} {field}")
    require(not remaining, "Missing verdicts")
    return totals


def check_rates(tables, observations, *, primary=False):
    for table, field in (("rates", "stratum"), ("blocks", "key")):
        seen = set()
        for row in tables[table]:
            k = row["method"], row["mode"], row["metric"]
            label = row[field]
            scale = {"edits": 5, "rewrites": 2}.get(k[2], 1)
            entries = [
                s
                for s, j, d in observations[k]
                if label in ({"all", d} if table == "rates" else {f"budget-test-{j:02d}"})
            ]
            require((k, label) not in seen and entries, "Unexpected group")
            seen.add((k, label))
            require(
                sum(entries) == int(row["hits"]) and len(entries) * scale == int(row["total"]), str(k)
            )
            if table == "rates":
                require(close(row["rate"], mean(entries) / scale), str(k))
        require(
            len(seen) == len(scope(primary)) * 2 * len(KINDS) * (3 if field == "stratum" else 25),
            "Incomplete groups",
        )


def check_pairs(tables, observations, *, primary=False):
    baselines = EXTERNAL if primary else COMPARATORS
    expected = {(m, p, t) for m in baselines for p in POINTS for t in KINDS}
    families = defaultdict(list)
    for row in tables["pairs"]:
        m, p, t = row["comparator"], row["mode"], row["metric"]
        expected.remove((m, p, t))
        a, b = observations[LITE, p, t], observations[m, p, t]
        scale = {"edits": 5, "rewrites": 2}.get(t, 1)
        sign = -1 if t in LOW else 1
        raw = [sign * (x - y) for (x, _, _), (y, _, _) in zip(a, b, strict=True)]
        blocks = [0] * 25
        for diff, (_, key, _) in zip(raw, a, strict=True):
            blocks[key] += diff
        n = len(raw) * scale
        require(n == int(row["denominator"]) and close(sum(raw) / n, row["advantage"]), "Paired rates")
        for field, values in (("sources", raw), ("keys", blocks)):
            for item, v in (("equal", 0), ("better", 1), ("worse", -1)):
                count = sum((int(x > 0) - int(x < 0)) == v for x in values)
                require(int(row[field + "_" + item]) == count, "Pairing")
        probability = exact(blocks)
        require(
            same_probability(row["key_p"], probability)
            and same_probability(row["source_p"], exact(raw)),
            "Sign test",
        )
        family = "descriptive"
        if m in EXTERNAL and p == "matched":
            if t == "all_safe":
                family = "primary"
            elif t in SECONDARY:
                family = "secondary"
        require(row["family"] == family, "Inference family")
        if family != "descriptive":
            families[family].append((probability, float(row["key_p_holm"])))
    require(not expected, "Missing comparisons")
    for k, n in (("primary", 3), ("secondary", 12)):
        require(len(families[k]) == n, "Missing tests")
        prev = 0
        for i, (prob, value) in enumerate(sorted(families[k])):
            prev = max(prev, min(1, (n - i) * prob))
            require(same_probability(prev, value), "Holm correction")


def check_costs(tables, *, primary=False):
    require(Counter(r["method"] for r in tables["timing"]) == Counter(scope(primary)), "Timing methods")
    expected = Counter(
        (m, str(b), o) for m in scope(primary) for b in (1, 4) for o in ("forward", "reverse", "pooled")
    )
    require(
        Counter((r["method"], r["batch"], r["order"]) for r in tables["benchmark"]) == expected,
        "Benchmark cells",
    )
    cards = {}
    for row in tables["timing"]:
        g = [x for x in tables["batches"] if x["method"] == row["method"]]
        require([int(x["first"]) for x in g] == list(range(0, 500, 4)), "Signed timing rows")
        for r in g:
            require(cards.setdefault(r["first"], r["card"]) == r["card"], "Unpaired hardware")
        issue = [float(x["issue_s"]) for x in g]
        read = [float(x[t + "_s"]) for x in g for t in QUERY]
        clean = [float(x["clean_s"]) for x in g]
        require(
            min(issue + read) > 0 and int(row["n_verifications"]) == 4 * len(read),
            "Invalid timing units",
        )
        for k, v in {
            "issue_s": mean(issue),
            "verify_s": mean(read),
            "clean_verify_s": mean(clean),
            "issue_median_s": median(issue),
            "verify_median_s": median(read),
            "combined_s": mean(issue) + mean(read),
            "combined_clean_s": mean(issue) + mean(clean),
        }.items():
            require(close(row[k], v), "Test timing " + k)
    times = {r["method"]: r for r in tables["timing"]}
    metrics = ("issue", "verify", "combined")
    require(
        Counter((r["comparator"], r["operation"]) for r in tables["paired_costs"])
        == Counter((m, t) for m in scope(primary) if m != LITE for t in metrics),
        "Incomplete paired timings",
    )
    for p in tables["paired_costs"]:
        metric = p["operation"] + "_s"
        ours = float(times[LITE][metric])
        ref = float(times[p["comparator"]][metric])
        require(
            close(ours, p["lite_s"])
            and close(ref, p["reference_s"])
            and close(ref - ours, p["saved_s"])
            and close(1 - ours / ref, p["fraction_saved"]),
            "Cost comparison mismatch",
        )
        require(
            int(p["batches"]) == 125
            and int(p["n"]) == 500
            and float(p["fraction_lo"]) <= float(p["fraction_hi"]),
            "Incomplete cost data",
        )
    for r in tables["benchmark"]:
        g = [
            x
            for x in tables["benchmark_batches"]
            if r["method"] == x["method"]
            and x["batch"] == r["batch"]
            and r["order"] in ("pooled", x["order"])
        ]
        require(
            len(g) == (20 if r["order"] == "pooled" else 10)
            and int(r["n"]) == len(g) * int(r["batch"]),
            "Replicates",
        )
        for field in ("issue_s", "clean_verify_s"):
            require(close(mean(float(x[field]) for x in g), r[field]), "Benchmark time")
        for kind in ("issue", "verify"):
            require(
                close(max(int(x[kind + "_bytes"]) for x in g) / 2**30, r[kind + "_peak_gib"]),
                "Memory peak",
            )


def check_quality(tables, *, primary=False):
    expected = Counter(
        (m, q, t)
        for m in (*scope(primary), "unsigned")
        for q in (("clean",) if m == "unsigned" else ("clean", *ATTACK))
        for t in ("source", "target", "clean_image")
    )
    require(
        Counter((r["method"], r["query"], r["metric"]) for r in tables["alignment"]) == expected,
        "Missing quality measurements",
    )
    values = defaultdict(list)
    for r in tables["clip"]:
        for metric in ("source", "target", "clean_image"):
            key = (r["method"], r["task"], metric)
            require(int(r["position"]) == len(values[key]), "Quality pairing")
            values[key].append(float(r[metric]))
    for r in tables["alignment"]:
        k = r["method"], r["query"], r["metric"]
        require(len(values[k]) == 500 and close(mean(values[k]), r["mean"]), "Alignment")
        difference = mean(values[LITE, k[1], k[2]]) - mean(values[k])
        require(close(difference, r["lite_minus_method"]), "Alignment difference")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--primary", action="store_true")
    args = cli.parse_args()
    tables = load_csv(args.folder)
    obs = ledger(tables, primary=args.primary)
    check_rates(tables, obs, primary=args.primary)
    check_pairs(tables, obs, primary=args.primary)
    check_costs(tables, primary=args.primary)
    check_quality(tables, primary=args.primary)
    print("Verified rates, decisions, paired tests, timings and alignment on", scope(args.primary))


if __name__ == "__main__":
    main()
