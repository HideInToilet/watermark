"""Select one configuration using only the 32- and 80-source development panels."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from experiments.frontier.controls import pixel_digest
from experiments.frontier.inputs import panel
from experiments.frontier.run import digests, read_cache
from experiments.frontier.suite import ATTACKS, BENIGN, load
from experiments.sd21.protocol import digest
from pilotbind.recovery.verified import agreement

from .calibrated import Calibrated, verdict
from .develop import OPTIONS, stamp
from .diagnose import aggregate, summary
from .engine import CONDITIONS, master, pixels, score_file, validate
from .protocol import lock, protocol
from .response_fit import ISSUER, read_example

GROUPS = {
    "single": ("solo10", "core12", "one24fast"),
    "double": ("pair10", "weak10", "pair14", "pair20", "two13fast"),
    "subbands": ("core14", "core18", "alloc18", "core22"),
    "multiple": ("three8fast", "four7fast", "three10fast"),
}
DEV = tuple(name for names in GROUPS.values() for name in names)
MAX_ISSUE = 3.64
MAX_READ = 1.09


def bind(name):
    """Rescoring can only change the decision rule on identical signed images and paths."""
    if name not in DEV:
        raise ValueError("Unexpected development recipe")
    target = "response_" + name
    old, new = OPTIONS[name], OPTIONS[target]
    if (
        not isinstance(new, Calibrated)
        or old.recipe != new.recipe
        or getattr(old, "spectrum", None) != new.spectrum
        or old.guard
        or new.guard
        or old.steps != 20
        or new.steps != 20
        or new.accept != 0.35
    ):
        raise ValueError("Changed issuer, inversion, or registered decision floor")
    return target, new


def augment(directory, group, record):
    """Recover any missing measurements from the same cached query and blind frame."""
    name, st, first = record["method"], record["stamp"], record["first"]
    if name not in DEV or record["panel"] != "dev" or len(group) != 4:
        raise ValueError("Only the 32-source development split is eligible")
    folder = pixels(directory, name, first, st)
    table = {(s["position"], s["task"]): s for s in record["scores"]}
    measured = []
    for task in CONDITIONS:
        wrong = task == "wrong_key"
        query = "clean" if wrong else task
        images, paths = read_cache(folder / (query + ".npz"), st)
        for row, ph, th, path in zip(group, pixel_digest(images), digests(paths), paths, strict=True):
            obs = table[row["position"], task]
            if (ph, th) != (obs["query"], obs["trace"]):
                raise ValueError("Mismatched development pixels or trajectory")
            key = ISSUER(master(name, row, wrong))
            raw = obs["raw"]
            z = read_example(path, raw, key)
            if z is not None and "response" in raw and raw["response"] != z:
                raise ValueError("Online and replayed blind responses differ")
            measured.append({**obs, "vector": z})
    return measured


def observations(work, name):
    folder = work / "dev"
    rows = panel()["dev"]
    if len(rows) != 32 or name not in DEV:
        raise ValueError("Unexpected development population")
    check = stamp(name, OPTIONS[name])
    batches = []
    for i in range(0, len(rows), 4):
        record = load(score_file(folder, name, i))
        batches.append(validate(record, name, OPTIONS[name], rows[i : i + 4], check))
    home = work / "screen" / (name + ".json.gz")
    source = digest([v["digest"] for v in batches])
    if not home.exists():
        seen = [augment(folder, rows[i * 4 : i * 4 + 4], v) for i, v in enumerate(batches)]
        payload = {"source": source, "records": seen}
        lock(home, {**payload, "digest": digest(payload)})
    data = load(home)
    if data["source"] != source or data["digest"] != digest(
        {"source": source, "records": data["records"]}
    ):
        raise ValueError("Development inputs changed")
    return rows, batches, data


def counts(accepted):
    safe = set.intersection(*(accepted[t] for t in BENIGN))
    risk = set.union(*(accepted[t] for t in ATTACKS))
    return {
        "all_safe": len(safe - risk),
        "clean": len(accepted["clean"]),
        "edits": sum(len(accepted[t]) for t in BENIGN[1:]),
        "rewrites": sum(len(accepted[t]) for t in ATTACKS),
        "wrong_key": len(accepted["wrong_key"]),
    }


def replay(work, name):
    target, variant = bind(name)
    model = variant.response.resolve()
    rows, batches, data = observations(work, name)
    yes = {rule: {t: set() for t in CONDITIONS} for rule in ("fixed57", "floor35", "response35")}
    errors = 0
    for batch, group in zip(batches, data["records"], strict=True):
        for s, original in zip(group, batch["scores"], strict=True):
            if {k: v for k, v in s.items() if k != "vector"} != original:
                raise ValueError("Different development identity or query order")
            pos, t, z, raw = s["position"], s["task"], s["vector"], s["raw"]
            if z is None:
                continue
            a = agreement(raw["fused"])
            evidence = {**raw, "response": z, "margin": model.margin(z)}
            for rule, passed in (
                ("fixed57", a >= 0.57),
                ("floor35", a >= 0.35),
                ("response35", verdict(evidence, variant)[0] == "W"),
            ):
                if passed:
                    yes[rule][t].add(pos)
            if pos in yes["response35"][t] and rows[pos]["issue"] != raw["index_hat"]:
                errors += 1
    source = aggregate(name, OPTIONS[name], rows, batches)
    results = {k: counts(v) for k, v in yes.items()}
    if results["fixed57"] != endpoints(source):
        raise ValueError("Development readout does not reproduce")
    return {
        "name": target,
        "observations": data["digest"],
        "n": 32,
        **results,
        "wrong_id": errors,
        "guided": variant.recipe.steps,
        "issue": source["issue"],
        "verify": source["verify"],
    }


def endpoints(row):
    by_task = dict(zip(CONDITIONS, row["pass"], strict=True))
    return {
        "all_safe": row["all_safe"],
        "clean": by_task["clean"],
        "edits": row["edits"],
        "rewrites": sum(by_task[t] for t in ATTACKS),
        "wrong_key": by_task["wrong_key"],
    }


def ranking(row):
    """Favor joint correctness, then fewer false accepts, higher utility and shorter time."""
    x = row["response35"]
    return (
        -x["all_safe"],
        x["rewrites"],
        -x["clean"] - x["edits"],
        -x["clean"],
        row["issue"] + row["verify"],
        row["guided"],
        row["name"],
    )


def winner(rows):
    eligible = [
        r
        for r in rows
        if r["wrong_id"] == 0
        and r["response35"]["wrong_key"] == 0
        and r["issue"] <= MAX_ISSUE
        and r["verify"] <= MAX_READ
    ]
    return min(eligible, key=ranking)["name"] if eligible else None


def shortlist(work):
    scores = {m: replay(work, m) for m in DEV}
    members = {k: winner([scores[m] for m in names]) for k, names in GROUPS.items()}
    if not any(members.values()):
        raise ValueError("No development schedule met the budget")
    stage = {
        "protocol": digest(protocol()),
        "fit": bind(DEV[0])[1].response.fit_digest,
        "groups": {k: list(names) for k, names in GROUPS.items()},
        "development": scores,
        "advance": members,
    }
    lock(work / "shortlist.json", stage)
    return stage


def choose(work):
    stage = shortlist(work)
    tuned = {}
    for name in stage["advance"].values():
        if name is None:
            continue
        variant = OPTIONS[name]
        s = summary(work, "tune", name, variant, count=80)
        tuned[name] = {
            "name": name,
            "n": 80,
            "guided": variant.recipe.steps,
            "response35": endpoints(s),
            "wrong_id": s["wrong_id"],
            "issue": s["issue"],
            "verify": s["verify"],
            "batches": digest(
                [load(score_file(work / "tune", name, i))["digest"] for i in range(0, 80, 4)]
            ),
        }
    chosen = winner(tuned.values())
    if chosen is None:
        raise ValueError("No tuned schedule met the budget")
    decision = {"development": digest(stage), "tune": tuned, "selected": chosen}
    lock(work / "selection.json", decision)
    return decision


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("action", choices=("measure", "shortlist", "select"))
    cli.add_argument("methods", nargs="*")
    args = cli.parse_args()
    os.umask(0o077)
    if args.action == "measure":
        for name in args.methods or DEV:
            bind(name)
            print("measured", name, observations(args.work, name)[2]["digest"], flush=True)
    elif args.methods:
        cli.error("Only measure can take an explicit subset of methods")
    elif args.action == "shortlist":
        stage = shortlist(args.work)
        for r in stage["development"].values():
            print(r["name"], r["response35"], r["issue"], r["verify"])
        print("advance", stage["advance"])
    else:
        print(choose(args.work))


if __name__ == "__main__":
    main()
