"""Native operating points and ROC areas retaining every unsuccessful read."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.frontier import archive as former
from experiments.frontier import sembind, suite, tripwire
from experiments.frontier.inference import BOOTSTRAPS, resamples
from experiments.frontier.report import canonical, encode
from experiments.sd21.protocol import hash_bytes
from pilotbind.recovery.verified import ACCEPT, agreement

from . import archive, operating
from .calibrated import verdict
from .protocol import CANDIDATE, EXTERNAL, arm

OLD = ("pilotbind", "pilotbind_2p")
SCORE = {
    "pilotbind": "agreement",
    "pilotbind_2p": "agreement",
    CANDIDATE: "margin",
    "gspp_s": "matched_bits",
    "tripwire_gspp": "semantic_score",
    "seal": "matched_patches",
}


def ranked(method, row, variant=None):
    """Vary only the final scalar threshold. All preceding checks stay fixed."""
    raw = row["raw"]
    if method in EXTERNAL:
        threshold = {
            "gspp_s": sembind.native("gspp_s")["minimum_matches"],
            "tripwire_gspp": tripwire.NATIVE,
            "seal": operating.seal.NATIVE,
        }[method]
        x = operating.statistic(method, raw)
        label = former.decision(method, row, None)
    else:
        x = -math.inf
        if method == CANDIDATE:
            if variant is None:
                raise ValueError("Need the registered reader")
            threshold = 0.0
            label = verdict(raw, variant)[0]
        elif method in OLD:
            threshold = ACCEPT
            label = former.decision(method, row, None)
        else:
            raise ValueError("Unknown reader")
        read = raw.get("fused")
        if raw["index_hat"] is not None and read and read["signed"] >= 5 and read["precision"] >= 3:
            a = agreement(read)
            if method == CANDIDATE:
                if a >= variant.accept:
                    x = raw["margin"]
            elif raw["pc"]["cos"] <= 0.2 and raw["pc"]["bits"] <= 34:
                x = a
    if (not math.isfinite(x) and x != -math.inf) or (x >= threshold) != (label == "W"):
        raise ValueError("Native decisions and thresholded scores differ")
    return float(x), label


def area(positive, negative, kp, kn, *, weights=None):
    """Bootstrap both classes with the same key multiplicities, including cross-key pairs."""
    p, n = np.asarray(positive), np.asarray(negative)
    kp, kn = np.asarray(kp), np.asarray(kn)
    if (
        p.ndim != 1
        or n.ndim != 1
        or kp.shape != p.shape
        or kn.shape != n.shape
        or set(kp) != set(kn)
        or not len(kp)
        or np.isnan(p).any()
        or np.isnan(n).any()
    ):
        raise ValueError("Unpaired or missing classes")
    keys = np.unique(kp)
    pos = [p[kp == key] for key in keys]
    neg = [np.sort(n[kn == key]) for key in keys]
    sizes = [np.array(list(map(len, s))) for s in (pos, neg)]
    pairs = np.empty((len(keys), len(keys)))
    for i, a in enumerate(pos):
        for j, b in enumerate(neg):
            ties = np.searchsorted(b, a, side="left") + np.searchsorted(b, a, side="right")
            pairs[i, j] = 0.5 * ties.sum()
    central = pairs.sum() / (len(p) * len(n))
    draws = resamples(len(keys)) if weights is None else np.asarray(weights)
    seq = np.sum((draws @ pairs) * draws, axis=1) / ((draws @ sizes[0]) * (draws @ sizes[1]))
    lo, hi = np.quantile(seq, [0.025, 0.975])
    return float(central), float(lo), float(hi)


def table(method, signed, null, sources, variant=None):
    vectors, ledgers, rates = {}, [], []
    q = (*suite.QUERY, "wrong_key")
    if len(signed) != 4500 or len(null) != 1000 or len(sources) != 500:
        raise ValueError("Incomplete scoring panel")
    records = {(r["task"], r["position"]): r for r in [*signed, *null]}
    if len(records) != 5500:
        raise ValueError("Repeated response")
    for t in (*q, "unmarked"):
        n = 1000 if t == "unmarked" else 500
        x, y = zip(*(ranked(method, records[t, i], variant) for i in range(n)), strict=True)
        block = np.arange(n) % 25 if n == 1000 else np.arange(n) // 20
        vectors[t] = (np.asarray(x), block)
        for i, (value, tag) in enumerate(zip(x, y, strict=True)):
            ledgers.append(
                {
                    "method": method,
                    "position": i,
                    "block": int(block[i]),
                    "task": t,
                    "statistic": SCORE[method],
                    "score": float(value).hex() if math.isfinite(value) else "gate",
                    "label": tag,
                }
            )
        d = Counter(y)
        rates.append(
            {
                "method": method,
                "task": t,
                "total": n,
                **{k: d[k] for k in "WFUN"},
                "pass_rate": d["W"] / n,
            }
        )
    for t, items in (("edits", suite.EDITS), ("benign", suite.BENIGN), ("rewrites", suite.ATTACKS)):
        cells = [r for r in rates if r["task"] in items]
        counts = {k: sum(r[k] for r in cells) for k in ("total", "W", "F", "U", "N")}
        rates.append(
            {"method": method, "task": t, **counts, "pass_rate": counts["W"] / counts["total"]}
        )
        vectors[t] = tuple(np.concatenate([vectors[item][k] for item in items]) for k in (0, 1))
    results = []
    for pos, neg in (
        ("clean", "unmarked"),
        ("edits", "unmarked"),
        ("clean", "reprompt_sd21"),
        ("clean", "reprompt_sd15"),
        ("clean", "rewrites"),
        ("benign", "rewrites"),
        ("edits", "rewrites"),
    ):
        p, kp = vectors[pos]
        n, kn = vectors[neg]
        a, lo, hi = area(p, n, kp, kn)
        results.append(
            {
                "method": method,
                "positive": pos,
                "negative": neg,
                "positive_n": len(p),
                "negative_n": len(n),
                "statistic": SCORE[method],
                "positive_gated": int(np.isneginf(p).sum()),
                "negative_gated": int(np.isneginf(n).sum()),
                "auc": a,
                "lo": lo,
                "hi": hi,
            }
        )
    return ledgers, rates, results


def build(folder, history):
    out = {"ranking": [], "native": [], "auc": []}
    if history:
        meta, old, _ = former.read(folder)
        data = {m: (old[m]["test"], old[m]["null_test"]) for m in (*OLD, *EXTERNAL)}
        evidence = meta["digest"]
        sources = suite.population(OLD[0], "test")
    else:
        primary = archive.read(folder, primary=True)
        data = {
            m: tuple([r for b in primary[m][s] for r in b["scores"]] for s in ("test", "negative"))
            for m in (CANDIDATE, *EXTERNAL)
        }
        evidence = archive.index(primary)["digest"]
        from .panel import public

        sources = public()["test"]
    if any(int(r["key"].split("-")[-1]) != i // 20 for i, r in enumerate(sources)):
        raise ValueError("Unexpected key assignment")
    for method, (signed, null) in data.items():
        v = arm(CANDIDATE)[1] if method == CANDIDATE else None
        for k, items in zip(out, table(method, signed, null, sources, v), strict=True):
            out[k].extend(items)
    return evidence, out


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--history", action="store_true")
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    evidence, tables = build(args.folder, args.history)
    files = {k + ".csv": encode(v) for k, v in tables.items()}
    index = {
        "evidence": evidence,
        "resamples": BOOTSTRAPS,
        "history": args.history,
        "hashes": {k: hash_bytes(v) for k, v in files.items()},
    }
    files["ranking.json"] = canonical(index)
    if not args.verify:
        args.dest.mkdir(parents=True, exist_ok=True)
    for name, raw in files.items():
        path = args.dest / name
        if not args.verify and not path.exists():
            with path.open("xb") as f:
                f.write(raw)
        if path.read_bytes().replace(b"\r\n", b"\n") != raw:
            raise ValueError("Ranked scores or ROC areas changed")
    for r in tables["auc"]:
        if r["negative"] == "rewrites":
            print(r["method"], r["positive"], *(round(r[k], 6) for k in ["auc", "lo", "hi"]))
    print("verified", evidence)


if __name__ == "__main__":
    main()
