"""Recompute the paired, single-draw quality table from compact sufficient statistics."""
import hashlib
import json
from math import fsum, isfinite, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "evidence/quality/paired_draw0.json"
SHA256 = "01cee91b29a1fe02bee51b7b23c8789681b78cc4b91adada541d109f22c1f47e"
LITE = "pilotbind_lite"
NAMES = {
    "unsigned": "无水印",
    LITE: "PilotBind Lite",
    "tripwire_gspp": "Tripwire 单编码器",
    "gspp_s": "SemBind GS++-S",
    "seal": "SEAL 基础版",
}


def load():
    raw = SOURCE.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected quality panel")
    return json.loads(raw)


def mean(values):
    if not values or not all(isfinite(x) for x in values):
        raise ValueError("Incomplete group")
    return fsum(values) / len(values)


def jackknife(values):
    """Delete one paired group of twenty observations at a time."""
    if len(values) < 2:
        raise ValueError("At least two groups required")
    mu = mean(values)
    return sqrt((len(values) - 1) * mean([(x - mu) ** 2 for x in values]))


def summarize(bundle):
    """Reconstruct distances and the paired Lite-minus-other spread."""
    blocks = bundle["groups"]
    if (bundle["version"], bundle["trial"], bundle["images"]) != (2, 0, 29500):
        raise ValueError("Unexpected draw")
    if blocks != list(range(295)):
        raise ValueError("Expected the specified 295 prompt groups")
    if any(set(bundle[k]) != set(NAMES) for k in ("distribution", "group_means", "omissions")):
        raise ValueError("Incomplete method coverage")
    dist = bundle["distribution"]
    omit = bundle["omissions"]
    result = {}
    for method in NAMES:
        r = dist[method]
        if r["n_ref"] != 4900 or any(r[k] != dist[LITE][k] for k in ("trace_Y", "YY")):
            raise ValueError("The methods must use a shared reference")
        fid = fsum([r["mean_sq"], r["trace_X"], r["trace_Y"], -2 * r["cross"]])
        kid = fsum([r["XX"], r["YY"], -2 * r["XY"]])
        if not isfinite(fid) or fid < 0 or not isfinite(kid):
            raise ValueError("Invalid distribution terms")
        v = bundle["group_means"][method]
        if len(v) != len(blocks) or not all(-1 <= x <= 1 for x in v):
            raise ValueError("Invalid alignment statistics")
        if len(omit[method]) != 245 or any(len(z) != 2 for z in omit[method]):
            raise ValueError("Incomplete paired omissions")
        diffs = [[x[c] - y[c] for x, y in zip(omit[LITE], omit[method], strict=True)] for c in (0, 1)]
        result[method] = dict(fid=fid, kid=kid, coco=mean(v[:245]), sdp=mean(v[245:]),
                              fid_se=jackknife(diffs[0]), kid_se=jackknife(diffs[1]))
    return result


def lines(results):
    for m, name in NAMES.items():
        y = results[m]
        yield (f"| {name} | {y['fid']:.3f} | {1000 * y['kid']:.3f} | "
               f"{y['coco']:.5f} | {y['sdp']:.5f} |")


if __name__ == "__main__":
    values = summarize(load())
    print("\n".join(lines(values)))
    for key, row in values.items():
        if key != LITE:
            print(f"Lite − {NAMES[key]} SE    FID = {row['fid_se']:.3f}    KID × 1000 = {1000 * row['kid_se']:.3f}")
