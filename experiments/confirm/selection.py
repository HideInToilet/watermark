"""Prospective operating-point comparison. Only original calibration rows enter a fit."""

from __future__ import annotations

from dataclasses import replace

from scipy.special import ndtri

from experiments.sd21.calibrate import cutoff, fit
from experiments.sd21.protocol import ARMS, CAL
from pilotbind.blind import Observation
from pilotbind.decision import content_thresholds, pilot_failure, shortfalls


def by_edit(rows, arm):
    policy = fit(rows, arm)
    eligible = {c: [] for c in CAL}
    readings = []
    for row in rows:
        obs = Observation.parse(row["observation"])
        if obs.status != "decoded" or pilot_failure(obs.reading):
            continue
        readings.append(obs.reading)
        s = obs.reading.scores
        if not policy.instance_only and (s["sscd"] < policy.sscd_min or s["phys_lf"] < policy.phys_min):
            continue
        eligible[row["condition"]].append(s["pooled"])
    tau = min(cutoff(v, 0.95 if k == "clean" else 0.90) for k, v in eligible.items())
    updated = replace(policy, pooled_min=tau, sscd_min=tau if policy.instance_only else policy.sscd_min)
    nominal = float(ndtri(1.0 - 0.025 / len(content_thresholds(updated))))
    envelope = max(max(shortfalls(r, updated).values()) for r in readings)
    return replace(updated, content_z=max(envelope, nominal))


def profiles(rows):
    return {
        f"{arm}_{name}": fn(rows[arm], arm)
        for arm in ARMS
        for name, fn in (("pooled", fit), ("by_edit", by_edit))
    }


def select(results):
    choices = []
    for name, data in results.items():
        c, b = data["clean"], data["edits"]
        f = data["reprompt"]
        if (c["n"], b["n"], f["n"]) != (64, 576, 384):
            raise ValueError("Incomplete selection panel")
        if c["W"] >= 61 and b["W"] >= 461 and b["F"] <= 11 and c["F"] == 0:
            choices.append(
                (
                    data["accepted_sources"],
                    f["W"],
                    -b["W"],
                    b["F"],
                    -c["W"],
                    not name.startswith("instance_"),
                    not name.endswith("_pooled"),
                    name,
                )
            )
    return min(choices)[-1] if choices else None
