"""Descriptive diagnostics on the selected releases, with all fitting restricted to historical data."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.frontier.report import canonical, encode
from experiments.frontier.suite import ATTACKS, BENIGN, QUERY, load
from experiments.sd21.protocol import digest, hash_bytes
from pilotbind.lite.response import WIDTH
from pilotbind.recovery.verified import READ_WEIGHTS, agreement

from . import archive
from .calibrated import Calibrated, verdict
from .engine import CONDITIONS
from .protocol import CANDIDATE, arm
from .response_fit import HISTORY, PENALTY, REWRITE_WEIGHT, N, fit, unpack
from .short_fit import STEPS, program


@dataclass(frozen=True)
class Rule:
    name: str
    columns: tuple[int, ...] = ()
    minimum: float = 0.35
    include: str = "both"
    registered: bool = False


CONTENT = tuple(range(4))
CORRELATION = tuple(range(4, 24))
POWER = tuple(range(24, 44))
ALL = CONTENT + CORRELATION + POWER
RULES = (
    Rule("pilot_gate", minimum=-1),
    Rule("content57", minimum=0.57),
    Rule("content52", minimum=0.52),
    Rule("content35"),
    Rule("linear_content", CONTENT),
    Rule("linear_channel", CORRELATION + POWER, -1),
    Rule("content_correlation", CONTENT + CORRELATION),
    Rule("content_energy", CONTENT + POWER),
    Rule("without_floor", ALL, -1),
    Rule("fit_sd21", ALL, include=ATTACKS[0]),
    Rule("fit_sd15", ALL, include=ATTACKS[1]),
    Rule("fit_original", ALL, include=HISTORY[0]),
    Rule("fit_two_pass", ALL, include=HISTORY[1]),
    Rule("registered", ALL, registered=True),
)


def sample(include):
    """Match the overall loss weight of the rewrites when using only one of the two."""
    n = N * len(QUERY)
    idx = np.arange(n * len(HISTORY))
    if include == "both":
        return idx
    if include in HISTORY:
        return idx[idx // n == HISTORY.index(include)]
    if include in ATTACKS:
        a = idx % len(QUERY)
        return np.repeat(idx, np.where(a < len(BENIGN), 1, 2 * (a == QUERY.index(include))))
    raise ValueError("Unknown historical subset")


def mask(x, columns):
    if x.ndim != 2 or x.shape[1] != WIDTH:
        raise ValueError("Wrong response width")
    z = np.zeros_like(x)
    z[:, columns] = x[:, columns]
    return z


def models(record, variant):
    if not isinstance(variant, Calibrated) or variant.steps != STEPS or variant.accept != 0.35:
        raise ValueError("This analysis requires the registered 20-step reader")
    signature = digest({"steps": STEPS, "parent": record["study"], "source": program()})
    if record.get("software") != signature or record.get("steps") != STEPS:
        raise ValueError("Unexpected historical read schedule")
    x, y, valid, _ = unpack(record)
    provenance = digest({"observations": digest(record), "ridge": PENALTY, "cost": REWRITE_WEIGHT})
    original = variant.response.resolve()
    if original.fit_digest != provenance:
        raise ValueError("The development panel does not match the released model")
    calibrated = {}
    for r in RULES:
        if not r.columns:
            calibrated[r.name] = (None, 0)
            continue
        ids = sample(r.include)
        rows = ids[valid[ids]]
        if r.registered or r.name == "without_floor":
            model = original
        else:
            model = fit(mask(x[rows], r.columns), y[rows], provenance)
        calibrated[r.name] = (model, len(np.unique(rows)))
    return calibrated


def arrays(group, n, tasks):
    table = {(s["position"], s["task"]): s["raw"] for b in group for s in b["scores"]}
    if len(table) != n * len(tasks):
        raise ValueError("Unpaired records")
    raw = [table[i, t] for i in range(n) for t in tasks]
    x = np.zeros((len(raw), WIDTH))
    usable = np.zeros(len(raw), bool)
    for i, row in enumerate(raw):
        read = row.get("fused")
        if row["index_hat"] is None or not read or read["signed"] < 5 or read["precision"] < 3:
            continue
        x[i] = row["response"]
        if not math.isclose(agreement(read), math.fsum(x[i, :4] * READ_WEIGHTS), abs_tol=1e-12):
            raise ValueError("Changed content readout")
        usable[i] = True
    return x, usable, raw


def decisions(r, fitted, prepared):
    x, eligible, _ = prepared
    ok = eligible & (np.array([math.fsum(row[:4] * READ_WEIGHTS) for row in x]) >= r.minimum)
    if r.columns:
        model = fitted[r.name][0]
        z = mask(x, r.columns)
        values = np.array([model.margin(row) for row in z])
        ok &= values >= 0
    return ok


def summarize(signed, null):
    q = signed.reshape((-1, len(CONDITIONS)))
    good = q[:, :6].all(axis=1)
    risk = q[:, 6:8].any(axis=1)
    return {
        "all_safe": int((good & ~risk).sum()),
        "clean": int(q[:, 0].sum()),
        "edits": int(q[:, 1:6].sum()),
        "reprompt_sd21": int(q[:, 6].sum()),
        "reprompt_sd15": int(q[:, 7].sum()),
        "rewrites": int(q[:, 6:8].sum()),
        "wrong_key": int(q[:, 8].sum()),
        "unmarked": int(null.sum()),
    }


def compare(data, record):
    _, v = arm(CANDIDATE)
    fitted = models(record, v)
    group = data[CANDIDATE]
    test = arrays(group["test"], 500, CONDITIONS)
    negative = arrays(group["negative"], 1000, ("unmarked",))
    actual = [np.array([verdict(row, v)[0] == "W" for row in a[2]]) for a in (test, negative)]
    results = []
    for r in RULES:
        signed, null = [decisions(r, fitted, a) for a in (test, negative)]
        if r.registered and not (np.array_equal(signed, actual[0]) and np.array_equal(null, actual[1])):
            raise ValueError("Registered readout did not reproduce")
        results.append(
            {
                "rule": r.name,
                "features": len(r.columns),
                "content_floor": None if r.minimum < 0 else r.minimum,
                "fit_unique": fitted[r.name][1],
                "historical_subset": r.include if r.columns else None,
                **summarize(signed, null),
            }
        )
    return results


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("historical", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--primary", action="store_true")
    args = cli.parse_args()
    data = archive.read(args.folder, primary=args.primary)
    record = load(args.historical)
    rows = compare(data, record)
    payload = encode(rows)
    manifest = {
        "history": digest(record),
        "evidence": archive.index(data)["digest"],
        "program": hash_bytes(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
        "ablation": hash_bytes(payload),
    }
    if not args.verify:
        args.dest.mkdir(parents=True, exist_ok=True)
    for name, raw in (("ablation.csv", payload), ("ablation.json", canonical(manifest))):
        path = args.dest / name
        if not args.verify and not path.exists():
            with path.open("xb") as handle:
                handle.write(raw)
        if path.read_bytes().replace(b"\r\n", b"\n") != raw:
            raise ValueError("Changed diagnostic table")
    print("verified", manifest["ablation"], len(rows), "rules")


if __name__ == "__main__":
    main()
