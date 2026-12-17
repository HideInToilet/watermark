"""Paired outcomes from verified scores. All ratios use the full eligible denominator."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

import numpy as np

from .archive import decision
from .expanded import entire
from .inference import (
    CANDIDATE,
    ENDPOINTS,
    FAMILIES,
    FOCUS,
    GS_CANDIDATE,
    apply_correction,
    clopper,
    interval,
    paired,
)
from .inputs import panel
from .suite import (
    ATTACKS,
    BENIGN,
    EDITS,
    FAMILY,
    GS_FOCUS,
    can_identify,
    can_report,
    key_block,
    population,
    size,
    tasks_for,
)

MODES = ("matched", "native")
COHORTS = ("all", "COCO", "SDP", "no_aux_text")
KEYS = tuple(f"test-{i:02d}" for i in range(25))
AUX = frozenset({85, 154})
EXTRA = ("edits", "benign", "rewrites")
DERIVED_RATES = ("any_edit_miss", "any_benign_miss", "either_rewrite", "both_rewrites")
DETAIL = (*ENDPOINTS, *EDITS, *DERIVED_RATES)
IDEAL = (*GS_FOCUS, "gs", "gs_s", "hilbert", "fari_gs", "csguard", "pgid_gs")


def cohorts(n):
    if n not in (200, 500):
        raise ValueError("Unexpected panel size")
    return (*COHORTS, "common200") if n == 500 else COHORTS


@lru_cache(maxsize=64)
def sources(group, n):
    rows = entire()[:n]
    if group == "all":
        selected = rows
    elif group == "common200" and n == 500:
        selected = rows[:200]
    elif group in ("COCO", "SDP"):
        selected = [r for r in rows if r["dataset"] == ("val" if group == "COCO" else "SDP")]
    elif group == "no_aux_text":
        selected = [r for r in rows if r["position"] not in AUX]
    elif group in KEYS:
        selected = [r for r in rows if r["key"] == group]
    else:
        raise ValueError("Unknown source stratum")
    if not selected or len(rows) != n:
        raise ValueError("Missing source stratum")
    return tuple(r["position"] for r in selected), tuple(r["key"] for r in selected)


def tasks(endpoint):
    if endpoint == "edits":
        return EDITS
    if endpoint == "rewrites":
        return ATTACKS
    if endpoint == "benign":
        return BENIGN
    return (endpoint,)


def make_outcomes(study, mode):
    actual = {}
    for m, data in study.items():
        if mode == "ideal":
            if m not in IDEAL:
                continue
            if FAMILY[m] in {"tripwire", "pilotgs", "geometry"}:
                # These methods always require 167 owner matches before content verification.
                point = data["point"]["native"]
            else:
                point = {"minimum_matches": 167}
        elif mode in MODES:
            point = data["point"][mode]
        else:
            raise ValueError("Unknown operating point")
        answers = {}
        for phase in ("test", "null_test"):
            table = population(m, phase)
            items = []
            for r in data[phase]:
                pos = r["position"]
                label = decision(m, r, point)
                expected = table[pos].get("issue")
                raw = r["raw"]
                idx = raw.get("index_hat")
                eligible = can_identify(m) and expected is not None and r["task"] != "wrong_key"
                after = raw.get("after") or {}
                later = after.get("index_hat")
                items.append(
                    {
                        "position": pos,
                        "task": r["task"],
                        "label": label,
                        "id_correct": int(eligible and idx == expected),
                        "id_wrong": int(eligible and idx is not None and idx != expected),
                        "id_absent": int(eligible and idx is None),
                        "id_recheck": int(eligible and later is not None),
                        "id_changed": int(eligible and later is not None and later != idx),
                        "id_recheck_wrong": int(eligible and later is not None and later != expected),
                    }
                )
            answers[phase] = {(v["position"], v["task"]): v for v in items}
        actual[m] = answers
    return actual


def basic(views, m, allow_id):
    n = len(views)
    counts = Counter(r["label"] for r in views)
    if not n or set(counts) - set("WFUN"):
        raise ValueError("Incomplete observations")
    identity = can_identify(m) and allow_id
    pgid = identity and FAMILY[m] == "pgid"

    def total(field, *, accepted=False, use=True):
        if not identity or not use:
            return None
        return sum(v[field] for v in views if not accepted or v["label"] == "W")

    rows = {
        "n": n,
        **{c: counts[c] for c in "WFUN"},
        "can_report": int(can_report(m)),
        "report_rate": counts["F"] / n if can_report(m) else None,
        "id_correct": total("id_correct"),
        "id_wrong": total("id_wrong"),
        "id_absent": total("id_absent"),
        "W_correct": total("id_correct", accepted=True),
        "W_wrong": total("id_wrong", accepted=True),
        "refined_id_present": total("id_recheck", use=pgid),
        "refined_id_changed": total("id_changed", use=pgid),
        "refined_id_wrong": total("id_recheck_wrong", use=pgid),
        "W_refined_wrong": total("id_recheck_wrong", accepted=True, use=pgid),
    }
    if identity and (
        rows["id_correct"] + rows["id_wrong"] + rows["id_absent"] != n
        or rows["W_correct"] + rows["W_wrong"] != rows["W"]
    ):
        raise ValueError("Inconsistent identification counts")
    return rows


def vector(answers, positions, task):
    if task in DERIVED_RATES:
        base = {
            "any_edit_miss": "edits",
            "any_benign_miss": "benign",
            "either_rewrite": "rewrites",
            "both_rewrites": "rewrites",
        }[task]
        values, width = vector(answers, positions, base)
        if base == "rewrites":
            result = (values > 0) if task == "either_rewrite" else (values == width)
        else:
            result = values < width
        return result.astype(np.int64), 1
    group = tasks(task)
    counts = [sum(answers[i, t]["label"] == "W" for t in group) for i in positions]
    return np.array(counts, dtype=np.int64), len(group)


def rates(values, keys, scale):
    passed = int(np.sum(values))
    n = len(values) * scale
    low, high = interval(values, keys, scale)
    cp_a, cp_b = clopper(passed, n) if scale == 1 else (None, None)
    return {
        "sources": len(values),
        "events": passed,
        "denominator": n,
        "rate": passed / n,
        "block_lo": low,
        "block_hi": high,
        "binomial_lo": cp_a,
        "binomial_hi": cp_b,
    }


def observations(mode, results):
    for m in results:
        answers = results[m]["test"]
        for group in cohorts(size(m)):
            pos, keys = sources(group, size(m))
            for task in (*tasks_for(m, "test"), *EXTRA):
                items = [answers[i, t] for i in pos for t in tasks(task)]
                counts = basic(items, m, task != "wrong_key")
                rate = rates(*ordered(answers, pos, keys, task))
                if rate["events"] != counts["W"] or rate["denominator"] != counts["n"]:
                    raise ValueError("Inconsistent denominators")
                yield {
                    "mode": mode,
                    "method": m,
                    "cohort": group,
                    "task": task,
                    **counts,
                    **rate,
                }


def ordered(answers, positions, keys, task):
    values, width = vector(answers, positions, task)
    return values, keys, width


def source_risks(mode, results):
    for m in results:
        v = results[m]["test"]
        for group in cohorts(size(m)):
            pos, keys = sources(group, size(m))
            for event in DERIVED_RATES:
                yield {
                    "mode": mode,
                    "method": m,
                    "cohort": group,
                    "event": event,
                    **rates(*ordered(v, pos, keys, event)),
                }
            if can_report(m):
                reported = [int(any(v[i, s]["label"] == "F" for s in BENIGN)) for i in pos]
                missed = [int(any(v[i, s]["label"] != "F" for s in ATTACKS)) for i in pos]
                for event, values in [("any_benign_F", reported), ("any_rewrite_not_F", missed)]:
                    yield {
                        "mode": mode,
                        "method": m,
                        "cohort": group,
                        "event": event,
                        **rates(values, keys, 1),
                    }


def negative(mode, results):
    subsets = {"all": range(1000), "natural": range(500), "generated": range(500, 1000)}
    controls = panel()["null_test"]
    for m in results:
        answers = results[m]["null_test"]
        for group, pos in subsets.items():
            values = [answers[i, "unmarked"] for i in pos]
            keys = [key_block(m, controls[i]) for i in pos]
            hits = [int(r["label"] == "W") for r in values]
            data = rates(hits, keys, 1)
            yield {
                "mode": mode,
                "method": m,
                "cohort": group,
                **basic(values, m, False),
                **data,
                "at_most_half_percent": int(data["rate"] <= 0.005),
                "upper_at_most_half_percent": int(data["binomial_hi"] <= 0.005),
            }


def comparisons(mode, results, reference=CANDIDATE, *, descriptive=False):
    """Use the intersection of the registered panels in every paired row."""
    ours = results[reference]["test"]
    pairs, primary = [], []
    for m, d in results.items():
        if m == reference or (reference == GS_CANDIDATE and m not in GS_FOCUS):
            continue
        n = min(size(m), size(reference))
        for group in cohorts(n):
            pos, keys = sources(group, n)
            for task in DETAIL:
                a, scale = vector(ours, pos, task)
                b, width = vector(d["test"], pos, task)
                if scale != width:
                    raise ValueError("Incompatible paired denominators")
                low = task in (*ATTACKS, *DERIVED_RATES)
                confirm = (
                    not descriptive
                    and mode == "matched"
                    and group == "all"
                    and m in FAMILIES[reference]
                    and task in ENDPOINTS
                )
                r = {
                    "mode": mode,
                    "reference": reference,
                    "method": m,
                    "cohort": group,
                    "task": task,
                    **paired(a, b, keys, scale, lower=low),
                    "primary": int(confirm),
                    "holm_p": None,
                    "key_holm_p": None,
                    "supported": None,
                    "key_supported": None,
                }
                if confirm:
                    primary.append(r)
                pairs.append(r)
    if mode == "matched" and not descriptive:
        apply_correction(primary, reference)
    return pairs


def by_block(mode, results, reference=CANDIDATE):
    controls = panel()["null_test"]
    for m, d in results.items():
        if reference == GS_CANDIDATE and m not in GS_FOCUS:
            continue
        n = size(m)
        for block, key in enumerate(KEYS[: n // 20]):
            pos, _ = sources(key, n)
            active = [r["position"] for r in controls if key_block(m, r) == block]
            for task in (*ENDPOINTS, *FOCUS, "wrong_key", "unmarked"):
                if task == "wrong_key" and task not in tasks_for(m, "test"):
                    continue
                ids, phase = (active, "null_test") if task == "unmarked" else (pos, "test")
                v, scale = vector(d[phase], ids, task)
                difference = None
                # A different key partition can pair the same negative images, but cannot
                # form a single paired issuer block. Wrong keys can also wrap differently.
                if task not in ("wrong_key", "unmarked") or size(reference) == size(m):
                    candidate, _ = vector(results[reference][phase], ids, task)
                    lower = task in (*ATTACKS, "wrong_key", "unmarked")
                    difference = float((candidate - v).mean() * (-1 if lower else 1) / scale)
                yield {
                    "mode": mode,
                    "reference": reference,
                    "method": m,
                    "block": key,
                    "task": task,
                    "W": int(v.sum()),
                    "n": len(ids) * scale,
                    "rate": float(v.mean() / scale),
                    "advantage": difference,
                }


def verdicts(comparison, nulls, study, reference=CANDIDATE):
    """Retain the separate negative-control, direction and multiplicity checks."""
    caps = {r["method"]: r for r in nulls if r["cohort"] == "all" and r["mode"] == "matched"}
    pair = {
        (r["method"], r["task"], r["cohort"]): r
        for r in comparison
        if r["mode"] == "matched" and r["reference"] == reference
    }
    for m in FAMILIES[reference]:
        all4 = [pair[m, t, "all"] for t in ENDPOINTS]
        bounded = all(study[k]["point"]["within_cap"] for k in (m, reference))
        observed = all(caps[k]["at_most_half_percent"] for k in (m, reference))
        interval_ok = all(caps[k]["upper_at_most_half_percent"] for k in (m, reference))
        strata = [
            pair[m, t, cohort]["advantage"] for t in (*ENDPOINTS, *FOCUS) for cohort in ("COCO", "SDP")
        ]
        focus = [pair[m, t, "all"]["advantage"] for t in FOCUS]
        wins = sum(r["supported"] for r in all4)
        yield {
            "reference": reference,
            "method": m,
            "n_sources": all4[0]["n_sources"],
            "key_supported": sum(r["key_supported"] for r in all4),
            "primary_higher": sum(r["advantage"] > 0 for r in all4),
            "primary_equal": sum(r["advantage"] == 0 for r in all4),
            "primary_worse": sum(r["advantage"] < 0 for r in all4),
            "primary_supported": wins,
            "focus_no_reversal": int(min(focus) >= 0),
            "strata_no_reversal": int(min(strata) >= 0),
            "both_calibration_caps": int(bounded),
            "both_test_caps": int(observed),
            "both_upper_bounds": int(interval_ok),
            "all_numeric_checks": int(
                bounded
                and observed
                and interval_ok
                and wins == 4
                and min(focus) >= 0
                and min(strata) >= 0
            ),
        }
