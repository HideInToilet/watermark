"""Create manuscript source data from the paired comparison and the independent check."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from .confirm.run import REPLACEMENT
from .confirm.selection import select
from .sd21.archive import HOME, require
from .sd21.protocol import EDITS, hash_bytes
from .sd21.replay import as_json, publish

EVIDENCE = HOME / "evidence"
LABELS = {
    "instance_pooled": "K1 pooled",
    "instance_by_edit": "K1 per edit",
    "main_pooled": "K4 pooled",
    "main_by_edit": "K4 per edit",
}
CONDITIONS = {
    "clean": "Clean",
    "edits": "Benign edits",
    "regen06": "Regeneration",
    "reprompt_sd21": "Reprompt SD 2.1",
    "reprompt_sd15": "Reprompt SD 1.5",
    "natural": "Natural photos",
}
STATES = ("W", "F", "U", "N")


def aggregate(root):
    paths = {
        "selection": root / "selection/summary.json",
        "measurement": root / "selection/queries.csv",
        "holdout": root / "holdout/summary.json",
    }
    compare, check = [json.loads(paths[k].read_bytes()) for k in ("selection", "holdout")]
    chosen = select(compare["profiles"])
    require(
        chosen in LABELS and chosen == check["chosen"] == compare["chosen"], "No common selected method"
    )
    hashes = {key: hash_bytes(f.read_bytes().replace(b"\r\n", b"\n")) for key, f in paths.items()}
    per_key = defaultdict(list)
    with paths["measurement"].open(encoding="utf8", newline="") as stream:
        for r in csv.DictReader(stream):
            per_key[r["profile"], r["block"]].append(r)
    require(len(per_key) == 64, "Incomplete comparison")
    settings = {}
    for key, label in LABELS.items():
        entry = compare["profiles"][key]
        blocks = []
        for block in sorted(b for profile, b in per_key if profile == key):
            rows = per_key[key, block]
            edits = [r for r in rows if r["condition"] in EDITS]
            other = [r for r in rows if r["condition"] in REPLACEMENT]
            require(
                len(edits) == 36 and len(other) == 24 and len({r["uid"] for r in rows}) == 4,
                "Unpaired or missing source",
            )
            blocks.append(
                {
                    "block": block,
                    "edits_W": sum(r["integrated"] == "W" for r in edits),
                    "accepted_sources": len({r["uid"] for r in other if r["integrated"] == "W"}),
                }
            )
        require(
            len(blocks) == 16
            and sum(k["edits_W"] for k in blocks) == entry["edits"]["W"]
            and sum(k["accepted_sources"] for k in blocks) == entry["accepted_sources"],
            "Count mismatch",
        )
        settings[key] = {
            "label": label,
            "blocks": blocks,
            "clean": entry["clean"],
            "edits": entry["edits"],
            "regen06": entry["regen06"],
            "reprompt": entry["reprompt"],
            "accepted_sources": entry["accepted_sources"],
        }
    decisions = {k: check["natural"] if k == "natural" else check["method"][k] for k in CONDITIONS}
    for x in decisions.values():
        require(sum(x[k] for k in STATES) == x["n"], "Lost a held-out observation")
    return {
        "input_sha256": hashes,
        "profile": chosen,
        "selection": settings,
        "holdout": decisions,
        "affected_sources": check["method"]["accepted_sources"],
    }


def latex(doc):
    label = LABELS[doc["profile"]].replace("per edit", "per-edit")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Blind verification of SD 2.1 releases. The first panel compares fixed operating points on 64 sources. Each source contributes nine benign edits and six Reprompt queries. Affected sources have at least one accepted Reprompt. The second panel uses 32 fresh sources under eight new keys and 900 unrelated photographs. W, F, U and N denote acceptance, a strong mismatch, abstention and no watermark detection, respectively. Only W counts as a forgery acceptance.}",
        r"\label{tab-pilotbind-decisions}",
        r"\par\smallskip\renewcommand{\arraystretch}{1.14}",
        r"\begin{tabular}{lrrrrrr}",
        r"\hline",
        r"Selection & Clean W & Edit W & Edit F & Regen. W & Reprompt W & Affected \\",
        r"Denominator & 64 & 576 & 576 & 64 & 384 & 64 \\",
        r"\hline",
    ]
    for key, name in LABELS.items():
        c = doc["selection"][key]
        values = [
            c["clean"]["W"],
            c["edits"]["W"],
            c["edits"]["F"],
            c["regen06"]["W"],
            c["reprompt"]["W"],
            c["accepted_sources"],
        ]
        cells = [name, *map(str, values)]
        if key == doc["profile"]:
            cells = [r"\textbf{" + v + "}" for v in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            r"\par\medskip",
            r"\begin{tabular}{lrrrrr}",
            r"\hline",
            r"Held-out " + label + r" & Total & W & F & U & N \\",
            r"\hline",
        ]
    )
    for key, name in CONDITIONS.items():
        q = doc["holdout"][key]
        lines.append(" & ".join([name, *[str(q[k]) for k in ("n", *STATES)]]) + r" \\")
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            r"\par\smallskip\footnotesize "
            + str(doc["affected_sources"])
            + r" of 32 held-out sources had at least one accepted Reprompt.",
            r"\end{table*}",
        ]
    )
    return ("\n".join(lines) + "\n").encode()


def compute(root=EVIDENCE):
    doc = aggregate(root)
    return {"decisions.json": as_json(doc), "decisions.tex": latex(doc)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HOME / "figures")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    publish(compute(), args.out, args.check)


if __name__ == "__main__":
    main()
