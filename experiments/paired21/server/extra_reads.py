"""Frozen natural negatives and verification of final Imprint-F outputs."""
from __future__ import annotations

import argparse
from unittest.mock import patch
import time
import numpy as np
from PIL import Image

from experiments.budget import imprint
from experiments.frontier.run import digests
from pilotbind.lite.response import ResponseReader
from pair_issue import (METHODS, T, TW, ROOT, C, Assets, LiteBackend, models, variant, key, sha, write,
                        pixel_digest, cohort, locked, load, batchfile, batches, digest)
from pair_quality import real
from impact_bank import STEPS, seal, schedule, batches as impact_batches

NEG=C/"natural"
IMPACT=C/"impact_read"
PUBLIC=ROOT/"cache/published_impact"


def restored(batch, m, release, protocol):
    pos=impact_batches()[batch]
    covers=[real(i,True) for i in pos]
    reference=[load(i-i%4, release)[m][i%4] for i in pos]
    tag=dict(plan=protocol, method=m, images=pixel_digest(reference), covers=pixel_digest(covers))
    src=PUBLIC/f"{m}-{batch}.npz"
    with patch.object(imprint,"STEPS",STEPS):
        images,elapsed=imprint.restored(src,tag)
    return images,dict(reference=pixel_digest(reference), cover=pixel_digest(covers),
                       quality=imprint.quality(covers,images), seconds=elapsed, file=sha(src))


def assess(b, systems, reader, imgs, positions, methods, task):
    images=pixel_digest(imgs)
    full=b.verification_path(imgs,50)
    trace=digests(full)
    result={}
    for m in methods:
        keys=[key(m,cohort()[i]) for i in positions]
        sys=systems[m]
        raw=(reader if m==T else sys.reader).score(imgs,full,keys)
        if m==T:
            z=b.verification_path(imgs,20)
            d=digests(z)
            native=sys.reader.score(imgs,z,keys)
            assert d==digests(z)
        else:
            d,native=trace,raw
        assert images==pixel_digest(imgs) and trace==digests(full)
        result[m]=[dict(position=i,task=task,image=x,trace50=q,native_trace=t,
                        raw50=f,native=n,decision=sys.classify(n))
                   for i,x,q,t,f,n in zip(positions,images,trace,d,raw,native,strict=True)]
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("natural","impact"))
    parser.add_argument("--all",action="store_true")
    args=parser.parse_args()
    negative=args.mode=="natural"
    release=locked()
    protocol=seal()
    jobs=list(range(0,1000,4)) if negative else list(range(len(impact_batches())))
    if not args.all:
        import os
        if int(os.environ["CARD"]) not in (4,5):
            raise ValueError("Unknown split")
        jobs=batches() if negative else jobs[int(os.environ["CARD"])-4::2]
    folder=NEG if negative else IMPACT
    folder.mkdir(exist_ok=True)
    start=time.monotonic()
    b=LiteBackend(Assets.from_env(transfer=False))
    systems=models(b)
    reader=ResponseReader(b,variant().recipe.strength)
    for j,i in enumerate(jobs):
        dest=folder/f"{i:04}.json"
        if dest.exists():
            import json
            prior=json.loads(dest.read_bytes())
            assert prior["release"]==release and prior["code"]==sha(__file__) and prior["protocol"]==protocol
            continue
        if negative:
            pos=list(range(i,i+4))
            imgs=[real(a,True) for a in pos]
            data=assess(b,systems,reader,imgs,pos,METHODS,"natural")
            meta={}
        else:
            pos=impact_batches()[i]
            data,meta={},{}
            for m in METHODS:
                imgs,meta[m]=restored(i,m,release,protocol)
                data.update(assess(b,systems,reader,imgs,pos,(m,),"imprint"))
        write(dest,dict(release=release,protocol=protocol,code=sha(__file__),batch=i,meta=meta,observations=data))
        if not negative or j%10==0:
            print(args.mode,j+1,len(jobs),round(time.monotonic()-start,1),flush=True)
    print("finished",args.mode,len(jobs))

if __name__=="__main__":
    main()
