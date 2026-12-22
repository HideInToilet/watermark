"""Reread sealed public RGB with 100 VAE fit steps and 50 empty-prompt inversions."""
from __future__ import annotations

import argparse
import csv
import fcntl
import gzip
import json
import os
from pathlib import Path
import time

from experiments.frontier.run import digests
from experiments.frontier import tripwire
from pilotbind.lite.response import ResponseReader
from pilotbind.recovery import inversion
from pair_issue import (ROOT, OUT, C, TASKS, METHODS, T, TW, Assets, LiteBackend, sha,
                        locked, write, pixel_digest, load, key, cohort, digest, variant)
import extra_reads
import export_paired as sanitize
from pair_read import stamp, load_rgb
from pair_quality import real
from impact_bank import seal, schedule

D = C/"decoder22"
RECORD = OUT/"decoder_protocol.json"
COUNT = 100
MODES = ("primary","extension","impact")
COLUMNS = ("cohort","position","method","task","image","score","id","table7")


def design(stage):
    if stage=="impact":
        z = schedule()
        return [z[i:i+2] for i in range(0,len(z),2)]
    if stage not in MODES:
        raise ValueError("Invalid cohort")
    j = int(stage=="extension")
    return [[sorted(range(20*g+domain,20*g+20,2),
                    key=lambda i:digest(["vae100/paired21",20261222,i]))[j]
             for domain in (0,1)] for g in range(50)]


def plan(create=False):
    meta=dict(reader=stamp(), impact=seal(), images=sha(OUT/"blind.csv.gz"),
              imprint=sha(OUT/"imprint.csv.gz"), program=sha(__file__), fit=sha(inversion.__file__),
              protocol="Same archived RGB, 100 decoder optimization steps with Adam lr .01 and 50 DDIM steps.",
              primary="100 paired sources from all 50 issuers. Same two thresholds after the added inversion. Eight-task joint.",
              comparisons="Same reader without added fit, same images. Also report Tripwire Table 7 decisions separately.",
              controls="Unmarked generation, natural and wrong key. No threshold refit.",
              extension="Disjoint balanced second 100 if compute is available. Report only complete cohorts.",
              groups={x:design(x) for x in MODES},tasks={"panel":[*TASKS,"wrong_key","natural","unsigned"],
                                                         "impact":["clean","imprint","natural"]})
    if create:
        D.mkdir(exist_ok=True,parents=True)
        if not RECORD.exists():
            write(RECORD,meta)
    if json.loads(RECORD.read_bytes())!=meta:
        raise ValueError("Reader plan changed")
    return meta,digest(meta)


def sources():
    out={}
    for file in ("blind.csv.gz","imprint.csv.gz"):
        with gzip.open(OUT/file,"rt",encoding="utf-8",newline="") as f:
            for r in csv.DictReader(f):
                k=(int(r["position"]),r["method"],r["task"])
                if k in out:
                    raise ValueError("Duplicate pixel record")
                out[k]=r["image"]
    if len(out)!=22048:
        raise ValueError("Incomplete pixel identities")
    return out


def public_images(indices, task, method, release, imprint):
    if task=="natural":
        return [real(i,True) for i in indices]
    if task=="imprint":
        where=[schedule().index(i) for i in indices]
        if len({i//4 for i in where})!=1:
            raise ValueError("Mismatched control pair")
        batch,_=extra_reads.restored(where[0]//4,method,release,imprint)
        return [batch[j%4] for j in where]
    if task in ("clean","unsigned"):
        m="unsigned" if task=="unsigned" else method
        return [load(i-i%4,release)[m][i%4] for i in indices]
    if task not in TASKS:
        raise ValueError("Unknown task")
    return [load_rgb(i-i%4,method,task)[i%4] for i in indices]


def dest(stage,index):
    return D/f"{stage}-{index:02d}.json"


def validate(data,tag,stage,indices,tasks,photos):
    if data["protocol"]!=tag or data["cohort"]!=stage:
        raise ValueError("Changed inputs")
    expected={(i,m,t) for i in indices for m in METHODS for t in tasks}
    rows=data["scores"]
    observed={(r["position"],r["method"],r["task"]):r for r in rows}
    if set(observed)!=expected or len(rows)!=len(expected):
        raise ValueError("Incorrect query set")
    for k,r in observed.items():
        if photos[k]!=r["image"]:
            raise ValueError("Changed image identity")
        if r["task"]=="wrong_key" and observed[k[0],k[1],"clean"]["trace"]!=r["trace"]:
            raise ValueError("Different clean inversion")
        if r["task"] in ("natural","unsigned") and observed[k[0],T,k[2]]["trace"]!=observed[k[0],TW,k[2]]["trace"]:
            raise ValueError("Control inversion differs")
    return rows


def run_batch(state,stage,indices,tasks):
    inv, readers, photos, release, imprint=state
    clean={}
    output=[]
    for task in tasks:
        shared=None
        for m in METHODS:
            if task=="wrong_key":
                imgs,trace=clean[m]
            elif shared is not None:
                imgs,trace=shared
            else:
                imgs=public_images(indices,task,m,release,imprint)
                if pixel_digest(imgs)!=[photos[i,m,task] for i in indices]:
                    raise ValueError("Incorrect image before inversion")
                trace=inv.invert(imgs,steps=100)
                if task in ("natural","unsigned"):
                    shared=(imgs,trace)
                if task=="clean":
                    clean[m]=(imgs,trace)
            hashes=digests(trace)
            keys=[key(m,cohort()[i],task=="wrong_key") for i in indices]
            raw=readers[m].score(imgs,trace,keys)
            if hashes!=digests(trace) or pixel_digest(imgs)!=[photos[i,m,task] for i in indices]:
                raise ValueError("Reader changed inputs")
            for i,r,h in zip(indices,raw,hashes,strict=True):
                output.append(dict(position=i,method=m,task=task,image=photos[i,m,task],raw=r,trace=h))
    return output


def run(stages,reverse):
    if os.environ.get("PILOTBIND_REMOTE")!="1" or os.environ.get("CARD") not in ("4","5","7"):
        raise RuntimeError("An authorized GPU is required")
    meta,tag=plan()
    photos=sources()
    b=LiteBackend(Assets.from_env(transfer=False))
    if b.torch.cuda.device_count()!=1 or not os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-"):
        raise RuntimeError("One device is required")
    readers={T:ResponseReader(b,variant().recipe.strength),TW:tripwire.Adapter(TW,b)}
    state=(inversion.Inverter(b),readers,photos,locked(),seal())
    print("loaded",tag,flush=True)
    for stage in stages:
        jobs=design(stage)
        tasks=meta["tasks"]["impact" if stage=="impact" else "panel"]
        for j in sorted(range(len(jobs)), reverse=reverse):
            path=dest(stage,j)
            with path.with_suffix(".lck").open("a") as hold:
                try:
                    fcntl.flock(hold,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not path.exists():
                    begin=time.monotonic()
                    out=run_batch(state,stage,jobs[j],tasks)
                    record=dict(protocol=tag,cohort=stage,scores=out,elapsed=time.monotonic()-begin)
                    validate(record,tag,stage,jobs[j],tasks,photos)
                    write(path,record)
                    print(stage,j,len(jobs),round(record["elapsed"],2),flush=True)
                validate(json.loads(path.read_bytes()),tag,stage,jobs[j],tasks,photos)
    print("worker finished",stages,flush=True)


def export(stage):
    meta,tag=plan()
    photos=sources()
    tasks=meta["tasks"]["impact" if stage=="impact" else "panel"]
    table=[]
    for j,indices in enumerate(design(stage)):
        data=json.loads(dest(stage,j).read_bytes())
        for r in validate(data,tag,stage,indices,tasks,photos):
            m,t,i,w=r["method"],r["task"],r["position"],r["raw"]
            score=sanitize.scalar(m,w)
            status=sanitize.status(w,i,t in ("wrong_key","natural","unsigned"))
            decision=tripwire.classify(TW,w,None) if m==TW else ""
            table.append(dict(cohort=stage,position=i,method=m,task=t,image=r["image"],score=score,
                              id=status,table7=decision))
    out=OUT/f"decoder_{stage}.csv.gz"
    sanitize.save_rows(out,table,COLUMNS)
    print("validated",len(table),stage,sha(out),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seal",action="store_true")
    cli.add_argument("--export",action="store_true")
    cli.add_argument("--reverse",action="store_true")
    cli.add_argument("stages",nargs="*")
    a=cli.parse_args()
    if a.seal:
        print("decoder",plan(True)[1])
    else:
        if not a.stages or not set(a.stages)<=set(MODES):
            cli.error("Choose complete cohorts")
        if a.export:
            for k in a.stages:
                export(k)
        else:
            run(a.stages,a.reverse)
