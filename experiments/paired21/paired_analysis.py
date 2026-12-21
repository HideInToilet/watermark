"""Paired evaluation with fixed cutoffs, one source per row and 20 sources per issuer."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

LITE, TRIP = "pilotbind_lite", "tripwire_gspp"
METHODS = (LITE, TRIP)
BENIGN = ("clean", "jpeg70", "blur3", "noise001", "median7", "resize05")
REWRITE = ("reprompt_sd21", "reprompt_full15")
CONTROLS = ("wrong_key", "unsigned", "natural")
TASKS = BENIGN + REWRITE + CONTROLS
FIELDS = ("method", "position", "task", "image", "native", "index_native", "score50", "index50")
CUTOFF = {LITE:0.4493044012080172, TRIP:-29.48525823257476}
N, BLOCK, REPEATS, SEED = 1000, 20, 50000, 20261221
ROOT = Path(__file__).resolve().parents[2] / "evidence" / "paired21"


def sign_test(blocks):
    """Two-sided paired randomization over whole issuer pairs, including ties."""
    if not len(blocks) or any(type(v) is not int for v in blocks):
        raise ValueError("Expected integer block totals")
    observed = abs(sum(blocks))
    hist = Counter({0:1})
    for value in blocks:
        nxt = Counter()
        for partial, n in hist.items():
            nxt[partial+value] += n
            nxt[partial-value] += n
        hist = nxt
    return sum(v for k,v in hist.items() if abs(k) >= observed) / (1 << len(blocks))


def holm(p):
    if not p or any(not 0 <= x <= 1 for x in p.values()):
        raise ValueError("Invalid p-values")
    running, out = 0., {}
    for j,(k,raw) in enumerate(sorted(p.items(), key=lambda x:x[1])):
        running = max(running, min(1., (len(p)-j)*raw))
        out[k] = running
    return out


@lru_cache(maxsize=4)
def draws(n):
    rng = np.random.default_rng(SEED)
    return rng.integers(0,n,size=(REPEATS,n))


def paired(left, right, per=1):
    a,b = np.asarray(left),np.asarray(right)
    if a.shape != b.shape or a.ndim != 1 or not len(a) or len(a)%BLOCK:
        raise ValueError("Expected paired complete clusters")
    if per < 1 or any(x.dtype.kind not in "ubi" or np.min(x)<0 or np.max(x)>per for x in (a,b)):
        raise ValueError("Expected bounded counts")
    d = a.astype(np.int64) - b.astype(np.int64)
    by = d.reshape(-1,BLOCK).sum(1)
    n = len(a)*per
    boot = by[draws(len(by))].sum(1) / n
    lo, hi = np.quantile(boot, (.025,.975))
    return dict(lite=int(a.sum()), tripwire=int(b.sum()), denominator=n, difference=float(d.sum()/n),
                ci95=[float(lo),float(hi)], p=sign_test(by.tolist()), blocks=len(by),
                sources_lite_higher=int((d>0).sum()), sources_tripwire_higher=int((d<0).sum()))


def decompose(b1, r1, b2, r2):
    """Symmetric accounting identity for the joint gap. R denotes both rewrites refused."""
    x,y,z,w = [np.asarray(v,dtype=np.int64) for v in (b1,r1,b2,r2)]
    normal = (x-z)*(y+w)
    refusal = (y-w)*(x+z)
    if not np.array_equal(normal+refusal, 2*(x*y-z*w)):
        raise ArithmeticError("Non-additive accounting")
    return {"normal_sources":float(normal.sum()/2), "rewrite_sources":float(refusal.sum()/2)}


def load(path):
    book={}
    with gzip.open(path,"rt",encoding="utf-8",newline="") as f:
        reader=csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected columns")
        for r in reader:
            if set(r)!=set(FIELDS):
                raise ValueError("Changed fields")
            m, i, t = r["method"], int(r["position"]), r["task"]
            k=m,i,t
            if k in book or m not in METHODS or not 0<=i<N or t not in TASKS:
                raise ValueError("Duplicate or invalid observation")
            if not re.fullmatch("[a-f0-9]{64}",r["image"]) or r["native"] not in ("W","F","U","N"):
                raise ValueError("Invalid RGB identity or decision")
            for key in ("index_native","index50"):
                states=("missing","present") if t in CONTROLS else ("missing","correct","different")
                if r[key] not in states:
                    raise ValueError("Invalid blind identifier outcome")
            if (r["native"]=="N") != (r["index_native"]=="missing"):
                raise ValueError("Inconsistent identifier")
            if m==TRIP and r["index_native"]!=r["index50"]:
                raise ValueError("Single Tripwire trace expected")
            if r["score50"]!="":
                v=float(r["score50"])
                if not math.isfinite(v) or r["index50"]=="missing":
                    raise ValueError("Invalid score")
                r["score50"]=v
            else:
                r["score50"]=None
            book[k]=r
    if len(book)!=N*len(METHODS)*len(TASKS):
        raise ValueError("Incomplete panel")
    for i in range(N):
        for t in ("natural","unsigned"):
            if book[LITE,i,t]["image"]!=book[TRIP,i,t]["image"]:
                raise ValueError("Unpaired control image")
        for m in METHODS:
            if book[m,i,"clean"]["image"]!=book[m,i,"wrong_key"]["image"]:
                raise ValueError("Different image at wrong key")
    for m in METHODS:
        for t in ("clean", "unsigned", "natural"):
            if len({book[m,i,t]["image"] for i in range(N)}) != N:
                raise ValueError("Repeated source")
    return book


def count_arrays(book, mode, positions):
    if mode not in ("common", "native"):
        raise ValueError("Unknown operating point")
    result = {}
    for m in METHODS:
        def array(fn):
            return np.array([[fn(book[m,i,t]) for t in TASKS] for i in positions], dtype=bool)
        if mode=="common":
            decision=array(lambda r:r["score50"] is not None and r["score50"]>=CUTOFF[m])
            available=array(lambda r:r["score50"] is not None)
            correct=array(lambda r:r["index50"]=="correct")
            refusal=available & ~decision
        else:
            decision=array(lambda r:r["native"]=="W")
            available=array(lambda r:r["native"] in ("W","F"))
            correct=array(lambda r:r["index_native"]=="correct")
            refusal=array(lambda r:r["native"]=="F")
        b=decision[:,:6].all(1)
        r=~decision[:,6:8].any(1)
        correct_all=correct[:,:8].all(1)
        result[m] = dict(
            accepted=decision, present=available, read_correct=correct, refusal=refusal,
            keep=b, reject=r, joint=b&r, all_id=correct_all,
            strict=b & correct_all & refusal[:,6:8].all(1),
            normal_total=decision[:,:6].sum(1), rewrite_total=decision[:,6:8].sum(1),
        )
    return result


def compare(book,mode,positions):
    data=count_arrays(book, mode, positions)
    a,b=data[LITE],data[TRIP]
    result={k:paired(a[k],b[k],n) for k,n in (("joint",1),("keep",1),("reject",1),
              ("normal_total",6),("rewrite_total",2),("strict",1),("all_id",1))}
    result["decomposition"]=decompose(a["keep"],a["reject"],b["keep"],b["reject"])
    for m,x in data.items():
        result[m]={t:{k:int(x[k][:,j].sum()) for k in ("accepted","present","read_correct","refusal")
                      if t not in CONTROLS or k!="read_correct"} for j,t in enumerate(TASKS)}
        result[m]["accepted_wrong_id"]=int((x["accepted"][:,:8]&~x["read_correct"][:,:8]).sum())
    return result


def analyze(book):
    result={}
    for label,idx in (("all",range(N)),("coco",range(0,N,2)),("sdp",range(1,N,2))):
        # Each stratum contains ten observations per key; the pooled inference is primary.
        if label=="all":
            result[label]={k:compare(book,k,idx) for k in ("common","native")}
        else:
            result[label]={}
            for mode in ("common","native"):
                arr=count_arrays(book, mode, idx)
                result[label][mode]={m:{k:int(x[k].sum()) for k in
                           ("joint","keep","reject","normal_total","rewrite_total","all_id","strict")}
                           for m,x in arr.items()}
    p=result["all"]
    result["adjusted"]=holm(dict(native_joint=p["native"]["joint"]["p"],
                                 normal=p["common"]["normal_total"]["p"],
                                 rewrite=p["common"]["rewrite_total"]["p"]))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows",type=Path,default=ROOT/"blind.csv.gz")
    args=parser.parse_args()
    print(json.dumps(analyze(load(args.rows)),indent=2,allow_nan=False))
