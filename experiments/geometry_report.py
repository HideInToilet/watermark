"""Recount the three blind, conditional geometry panels with the standard library."""
import csv
import gzip
import hashlib
import io
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "evidence/assessment/geometry.csv.gz"
DIGEST = "44ad9715c3c22c969de52007810eb551c6406315ef7057ffe321455f8bf9fb86"
CROP = "Crop90+JPEG50"
HARD = "Crop90+JPEG25"
CONDITIONS = {
    "transfer": (20, 8, ("Clean", "JPEG25", "Crop90", "Rotate+10", "OffCenterCrop80", CROP, HARD),
                 ("Crop90", "Rotate+10", CROP), ("amplitude", "phase")),
    "replication": (16, 6, ("Clean", "Crop80", "Rotate-12", CROP),
                    ("Crop80", "Rotate-12", CROP), ("magnitude", "phase")),
    "compression": (20, 8, (CROP, HARD), (CROP, HARD), ("phase", "fourth")),
}


def archive():
    raw = gzip.decompress(ARCHIVE.read_bytes())
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("The decision archive has changed")
    return list(csv.DictReader(io.StringIO(raw.decode("ascii"))))


def validate(rows):
    """The two policies must see the same direct verdict for every input."""
    pair = {}
    direct = {}
    for r in rows:
        name, j, arm, task, rule = r["panel"], int(r["subject"]), r["arm"], r["task"], r["rule"]
        groups, size, tasks, controls, rules = CONDITIONS[name]
        if not (0 <= j < groups * size and j // size == int(r["group"])):
            raise ValueError("Subject outside the selected block")
        if rule not in rules or arm not in ("signed", "unsigned", "wrong"):
            raise ValueError("Unexpected method or source")
        if task not in (tasks if arm == "signed" else controls):
            raise ValueError("Ineligible condition")
        labels = {"W", "F", "U", "N"}
        if arm == "signed":
            labels = {v + z for v in labels for z in "01"}
        key = name, j, arm, task
        a, b = r["baseline"], r["decision"]
        if direct.setdefault(key, a) != a or a not in labels or b not in labels:
            raise ValueError("Incompatible direct outcomes")
        retry = int(r["read_twice"])
        if retry not in (0, 1) or (retry and a[0] != "N") or (not retry and a != b):
            raise ValueError("Read outside the conditional retry policy")
        if (key, rule) in pair:
            raise ValueError("Duplicate observation")
        pair[key, rule] = b, retry
    expected = sum(n * size * (len(tasks) + 2 * len(controls)) * len(rules)
                   for n, size, tasks, controls, rules in CONDITIONS.values())
    if len(pair) != expected:
        raise ValueError("Incomplete geometry panel")
    return direct, pair


def metrics(data, panel, rule, tasks=None):
    """Only a W with the correct identifier counts as successful retention."""
    direct, pairs = data
    groups, size, default, controls, choices = CONDITIONS[panel]
    tasks = default if tasks is None else tuple(tasks)
    if not tasks or not set(tasks) <= set(default) or len(set(tasks)) != len(tasks):
        raise ValueError("A nonempty set of signed conditions is required")
    if rule != "direct" and rule not in choices:
        raise ValueError("Unknown rule")
    counts = Counter()
    successful = []
    for j in range(groups * size):
        good = True
        for t in tasks:
            for arm in (("signed", "unsigned", "wrong") if t in controls else ("signed",)):
                key = panel, j, arm, t
                a = direct[key]
                b, retry = (a, 0) if rule == "direct" else pairs[key, rule]
                counts[arm] += 1
                counts[arm + "_reads"] += retry
                counts["new_F"] += b[0] == "F" and a[0] != "F"
                counts["new_U"] += b[0] == "U" and a[0] != "U"
                if arm == "signed":
                    good = good and b == "W1"
                    counts["retained"] += b == "W1"
                    counts["wrong_id"] += b == "W0"
                else:
                    counts["control_pass"] += b == "W"
        successful.append(int(good))
    counts["joint"] = sum(successful)
    counts["sources"] = len(successful)
    return counts, successful


def exact_p(delta):
    """Two-sided sign randomization under groupwise exchangeability."""
    table = Counter({0: 1})
    for v in delta:
        stage = Counter()
        for k, count in table.items():
            stage[k + v] += count
            stage[k - v] += count
        table = stage
    observed = abs(sum(delta))
    return sum(n for k, n in table.items() if abs(k) >= observed) / 2 ** len(delta)


def comparisons(data):
    for name, (n, size, _, _, rules) in CONDITIONS.items():
        tasks = ("Crop90", "Rotate+10") if name == "transfer" else (CROP,)
        values = [metrics(data, name, rule, tasks) for rule in rules]
        a, b = (v[1] for v in values)
        differences = [sum(b[j:j+size]) - sum(a[j:j+size]) for j in range(0, len(a), size)]
        yield (name, n * size, sum(a), sum(b), exact_p(differences))


if __name__ == "__main__":
    records = validate(archive())
    for key, total, one, two, p in comparisons(records):
        print(key, CONDITIONS[key][-1], one, two, "of", total, "paired p", p)
        for method in CONDITIONS[key][-1]:
            print(method, dict(metrics(records, key, method)[0]))
