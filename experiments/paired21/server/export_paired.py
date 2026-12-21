"""Sanitize and validate the independent panel. No prompt, key or issued ID is exported."""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math

import numpy as np

from pilotbind.recovery.verified import agreement
from experiments.budget import calibrated
from experiments.frontier import tripwire
from pair_issue import (T, TW, METHODS, ROOT, OUT, Q, TASKS, load, locked, write, sha, digest,
                        batchfile, pixel_digest, cohort, variant)
from pair_read import stamp, validate, load_rgb
from pair_quality import real
from impact_bank import seal, batches
import extra_reads as extra
import paired_analysis as audit


def scalar(m, raw):
    if raw["index_hat"] is None:
        return None
    if m==TW:
        return None if raw["mismatch"] is None else float(raw["score"])
    f=raw.get("fused")
    if not f or f["signed"]<5 or f["precision"]<3:
        return None
    return float(agreement(f))


def status(raw, pos, control):
    if raw["index_hat"] is None:
        return "missing"
    if control:
        return "present"
    return "correct" if int(raw["index_hat"])==cohort()[pos]["issue"] else "different"


def public(m, v):
    native=v["native"]
    raw=v["raw50"]
    decision=(calibrated.verdict(native,variant())[0] if m==T
              else tripwire.classify(m,native,None))
    assert v["decision"]==decision
    if m==TW:
        assert native==raw and v["native_trace"]==v["trace50"]
    pos=v["position"]
    control=v["task"] in audit.CONTROLS
    z=scalar(m,raw)
    assert z is None or math.isfinite(z)
    return dict(method=m,position=pos,task=v["task"],image=v["image"],native=decision,
                index_native=status(native,pos,control),score50=z,index50=status(raw,pos,control))


def verified(i, release, reader):
    rgb=load(i,release)
    source=sha(batchfile(i))
    paired=[]
    for m in METHODS:
        rec=validate(i,m,reader,source)
        for t in (*TASKS,"wrong_key","unsigned"):
            obs=[x for x in rec["observations"] if x["task"]==t]
            images=rgb[m] if t in ("clean","wrong_key") else (
                rgb["unsigned"] if t=="unsigned" else load_rgb(i,m,t))
            assert pixel_digest(images)==[v["image"] for v in obs]
            paired.extend(public(m,v) for v in obs)
    return paired


def extra_batch(home, i, task, positions, protocol, release):
    f=home/f"{i:04}.json"
    rec=json.loads(f.read_bytes())
    assert (rec["release"],rec["protocol"],rec["code"],rec["batch"])==(
        release,protocol,sha(extra.__file__),i)
    result=[]
    for m in METHODS:
        obs=rec["observations"][m]
        if task=="natural":
            imgs=[real(p,True) for p in positions]
        else:
            imgs,meta=extra.restored(i,m,release,protocol)
            assert meta==rec["meta"][m]
        assert [r["position"] for r in obs]==positions and all(r["task"]==task for r in obs)
        assert pixel_digest(imgs)==[r["image"] for r in obs]
        result.extend(public(m,r) for r in obs)
    return result,rec["meta"]


def save_rows(path, public_rows, fields):
    temp=path.with_suffix(".partial")
    with temp.open("wb") as raw:
        with gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as z:
            with io.TextIOWrapper(z,encoding="utf-8",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
                writer.writeheader()
                writer.writerows(sorted(public_rows,key=lambda r:(r["position"],r["method"],r["task"])))
    temp.replace(path)


def panel():
    release,reader,protocol=locked(),stamp(),seal()
    assert tuple(METHODS)==audit.METHODS and TASKS==audit.BENIGN+audit.REWRITE
    rules=json.loads(Q.read_bytes())
    assert audit.CUTOFF=={k:rules[k]["cutoff"] for k in METHODS}
    rows=[]
    for i in range(0,audit.N,4):
        rows.extend(verified(i,release,reader))
        pos=list(range(i,i+4))
        neg,_=extra_batch(extra.NEG,i,"natural",pos,protocol,release)
        rows.extend(neg)
        if i%100==0:
            print("validated",i+4,flush=True)
    path=OUT/"blind.csv.gz"
    save_rows(path,rows,audit.FIELDS)
    result=audit.analyze(audit.load(path))
    write(OUT/"paired.json",result)
    print(json.dumps(result["all"]["common"]["joint"]))


def impact():
    release,protocol=locked(),seal()
    panel=audit.load(OUT/"blind.csv.gz")
    data=[]
    for i,ids in enumerate(batches()):
        rows,meta=extra_batch(extra.IMPACT,i,"imprint",ids,protocol,release)
        for r in rows:
            m,pos=r["method"],r["position"]
            j=ids.index(pos)
            for field,task in (("reference","clean"),("cover","natural")):
                assert meta[m][field][j]==panel[m,pos,task]["image"]
            data.append(dict(**r,**meta[m]["quality"][j]))
    save_rows(OUT/"imprint.csv.gz",data,(*audit.FIELDS,"psnr","ssim"))
    print("verified Imprint-F",len(data))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("panel","impact"))
    args=parser.parse_args()
    (panel if args.phase=="panel" else impact)()
