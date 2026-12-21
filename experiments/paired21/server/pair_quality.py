"""Equal-size distribution diagnostics, source text alignment and unmarked images."""
from __future__ import annotations

import argparse
import hashlib
import os
import time
import json
from pathlib import Path
from functools import lru_cache

from PIL import Image
import numpy as np

from experiments.visual_quality import features, numerical
from pair_issue import (ARMS, ROOT, C, OUT, sha, load, write, digest, locked,
                        batchfile, cohort, pixel_digest)

BANK = ROOT / "quality"
WORK = C / "quality"
COUNT = 1000
EVAL = ("real", *ARMS)


@lru_cache(None)
def selection():
    root = Path(os.environ["PAIR_PHOTOS"])
    def priority(f, label):
        return hashlib.sha256((label+f.name).encode()).digest()
    pool = list(root.glob("*.jpg"))
    if len(pool) < 2000:
        raise ValueError("Incomplete COCO test2017 pool")
    # Keep the separate GenEval experiment's natural controls out of this bank.
    held = set(sorted(pool, key=lambda f: priority(f,"watermark2/geneval/intent/1/photo/"))[:553])
    return sorted(set(pool)-held, key=lambda f: priority(f,"pilotbind/paired/20261221/real/"))[:COUNT]


def setup():
    WORK.mkdir(parents=True,exist_ok=True)
    source = [dict(name=f.name, sha=sha(f)) for f in selection()]
    if len(set(r["sha"] for r in source)) != COUNT:
        raise ValueError("Repeated photograph")
    info = dict(release=locked(), source="COCO test2017", photos=digest(source), n=COUNT,
                scoring="direct RGB Inception pool3, raw unscaled CLIP ViT-g/14 cosine",
                method="FID and KID on equal size pools; report COCO and SDP strata separately",
                scripts=[sha(x) for x in (__file__,features.__file__,numerical.__file__)],
                assets=dict(inception=features.FID_SHA,clip=features.CLIP_SHA))
    for path, data in ((WORK/"photos.json",source), (OUT/"quality_protocol.json",info)):
        if not path.exists():
            write(path,data)
        if json.loads(path.read_bytes()) != data:
            raise ValueError("Quality protocol changed")
    print("quality", digest(info), flush=True)


@lru_cache(None)
def table():
    info = json.loads((OUT/"quality_protocol.json").read_bytes())
    data = json.loads((WORK/"photos.json").read_bytes())
    if (len(data) != COUNT or digest(data) != info["photos"] or info["release"] != locked() or
            info["scripts"] != [sha(x) for x in (__file__,features.__file__,numerical.__file__)]):
        raise ValueError("Pool identity error")
    if [r["name"] for r in data] != [p.name for p in selection()]:
        raise ValueError("Unexpected control order")
    return data


def real(i, resized):
    f = selection()[i]
    if sha(f) != table()[i]["sha"]:
        raise ValueError("Changed photograph")
    with Image.open(f) as im:
        rgb = im.convert("RGB")
    return rgb.resize((512,512),Image.Resampling.BICUBIC) if resized else rgb


def field(mode,m,i):
    return WORK/f"{mode}-{m}-{i:04}.npz"


def extract(mode, cpu):
    table()
    tag = sha(OUT/"quality_protocol.json")
    release = locked()
    if mode == "clip":
        model = features.TextImage(BANK,cpu=cpu)
    else:
        model = features.Inception(BANK,cpu=cpu)
    begin = time.monotonic()
    for i in range(0,COUNT,4):
        methods = ("real",) if mode=="real" else ARMS
        if all(field(mode,m,i).exists() for m in methods):
            continue
        if mode=="real":
            rgb = {"real":[real(j,False) for j in range(i,i+4)]}
        else:
            rgb = load(i,release)
        if mode=="clip":
            text = model.embed(text=[r["text"] for r in cohort()[i:i+4]])
        for m in methods:
            dest = field(mode,m,i)
            if dest.exists():
                continue
            imgs=rgb[m]
            ids=[r["sha"] for r in table()[i:i+4]] if m=="real" else pixel_digest(imgs)
            if mode=="clip":
                values=(text * model.embed(images=imgs)).sum(1)
            else:
                values=model(imgs)
            tmp=dest.with_suffix(".tmp.npz")
            np.savez(tmp, values=values, signature=tag, ids=ids, mode=mode, method=m, start=i)
            tmp.replace(dest)
        if i%100==0 or i+4==COUNT:
            print(mode,i+4,round(time.monotonic()-begin,1),flush=True)
    print("done",mode,COUNT,flush=True)


def recover(mode, m, i, ids, tag):
    with np.load(field(mode,m,i),allow_pickle=False) as a:
        if (a["ids"].tolist()!=ids or str(a["signature"])!=tag or int(a["start"])!=i
                or str(a["mode"])!=mode or str(a["method"])!=m):
            raise ValueError("Metric inputs do not match the release")
        data=a["values"]
    if data.shape != ((4,) if mode=="clip" else (4,2048)) or not np.isfinite(data).all():
        raise ValueError("Invalid metric features")
    return data


def report():
    tag=sha(OUT/"quality_protocol.json")
    rel=locked()
    bank={m:[] for m in EVAL}
    clip={m:[] for m in ARMS}
    for i in range(0,COUNT,4):
        rgb=load(i,rel)
        bank["real"].append(recover("real","real",i,[r["sha"] for r in table()[i:i+4]],tag))
        for m in ARMS:
            ids=pixel_digest(rgb[m])
            bank[m].append(recover("signed",m,i,ids,tag))
            clip[m].append(recover("clip",m,i,ids,tag))
    bank={k:np.concatenate(v) for k,v in bank.items()}
    clip={k:np.concatenate(v) for k,v in clip.items()}
    res={}
    for label,idx in (("all",np.arange(COUNT)),("coco",np.arange(0,COUNT,2)),("sdp",np.arange(1,COUNT,2))):
        stats={}
        for m in ARMS:
            x=bank[m][idx]
            stats[m]=dict(n=len(idx), alignment=numerical.clip_delta(clip[m][idx],clip["unsigned"][idx],idx//20))
            for base in ("real","unsigned"):
                if m != base:
                    y=bank[base][idx]
                    stats[m][base]=dict(fid=numerical.fid(x,y),kid=numerical.kid(x,y))
        stats["paired_clip"]=numerical.clip_delta(clip[ARMS[0]][idx],clip[ARMS[1]][idx],idx//20)
        res[label]=stats
    write(OUT/"quality.json",res)
    write(OUT/"cosines.json",{k:v.tolist() for k,v in clip.items()})
    print("complete",res["all"]["paired_clip"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("setup","real","signed","clip","report"))
    parser.add_argument("--cpu",action="store_true")
    args=parser.parse_args()
    if args.mode=="setup":
        setup()
    elif args.mode=="report":
        report()
    else:
        extract(args.mode,args.cpu)
