"""CLIP-L alignment on the exact original and two saved Reprompt images."""
from __future__ import annotations

import time
import numpy as np

from experiments.frontier.quality import Clip, alignment
from pair_issue import (C, METHODS, TASKS, OUT, load, locked, write, sha, cohort, pixel_digest,
                        batchfile)
from pair_read import load_rgb, stamp, validate


def main():
    reader=stamp()
    release=locked()
    before=time.monotonic()
    c=Clip()
    scores=[]
    for i in range(0,1000,4):
        group=cohort()[i:i+4]
        inputs=load(i,release)
        source=c.embed(text=[r["text"] for r in group])
        target=c.embed(text=[r["target"] for r in group])
        for m in METHODS:
            ref=validate(i,m,reader,sha(batchfile(i)))
            clean=c.embed(images=inputs[m])
            for task in ("clean",*TASKS[-2:]):
                imgs=inputs[m] if task=="clean" else load_rgb(i,m,task)
                ids=pixel_digest(imgs)
                assert [r["image"] for r in ref["observations"] if r["task"]==task]==ids
                v=clean if task=="clean" else c.embed(images=imgs)
                points=alignment(v,source,target,clean)
                for j,(p,k) in enumerate(zip(points,ids,strict=True)):
                    scores.append(dict(method=m,position=i+j,task=task,image=k,**p))
        if i%100==0:
            print("CLIP-L",i+4,round(time.monotonic()-before,1),flush=True)
    assert len(scores)==6000
    write(OUT/"alignment.json",scores)
    print("finished",len(scores))

if __name__=="__main__":
    main()
