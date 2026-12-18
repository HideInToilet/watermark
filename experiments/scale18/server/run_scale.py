"""Remote-only restartable runner, one GPU per process, independent four-image records."""
import argparse,os,sys,time,fcntl,gc,itertools
from contextlib import contextmanager
from pathlib import Path
from design import *
from experiments.budget import controls,quality
from experiments.frontier.controls import load_batch
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend

@contextmanager
def exclusive(path):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.with_suffix('.lock').open('ab') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def signed(part,methods,rows,b):
    assert set(methods)<=(set(MAIN)|set(EXTERNAL)) and not set(methods).intersection(ORIGINAL[part])
    assert not (set(methods)&set(EXTERNAL) and set(methods)&set(MAIN))
    systems={m:system(m,b) for m in methods}
    # The benchmark calls this dependency for the registered key and again for the wrong-key query.
    engine.master=owner
    start=time.monotonic()
    for j in range(0,len(rows),4):
        group=rows[j:j+4]
        i=group[0]['position']
        if set(methods)<=set(MAIN):
            order=[m for m in ORDER[(i//4)%6] if m in methods]
        else:
            order=methods if (i//4)%2==0 else methods[::-1]
        for m in order:
            f=engine.score_file(root(part,m)/'test',m,i)
            with exclusive(f):
                if not f.exists():
                    system_m=systems[m]
                    sig=stamp(part,m)
                    picks=engine.pixels(root(part,m)/'test',m,i,sig)
                    raw,times=engine.signed_batch(system_m,group,picks,retain=True)
                    payload=engine.record(m,system_m.variant,group,sig,raw,times)
                    engine.validate(payload,m,system_m.variant,group,sig)
                    save_once(f,payload)
                rec=info(part,m,i)
            assert len(rec['scores'])==36
            labels=[outcome(m,s['raw']) for s in rec['scores']]
            print('signed',part,m,i,''.join(labels),round(time.monotonic()-start,1),flush=True)
    print('complete',part,methods,len(rows),flush=True)

def nulls(control,methods,lo,stop,b):
    assert set(methods)<={G,P,TP}
    systems={m:system(m,b) for m in methods}
    rows=negative(control)
    start=time.monotonic()
    for i in range(lo,stop,4):
        group=rows[i:i+4]
        if control=='calibration':
            images,paths=load_batch(F/'controls'/'null_cal'/f'{i:04d}.npz',group)
        else:
            images,paths=controls.unsigned(None,B,group)
        require=[m for m in methods if not engine.score_file(S/'base'/control,m,i).exists()]
        fast=None
        if any(m in MAIN for m in require):
            fast,dt=engine.timed(b,b.verification_path,images,20)
        for m in methods:
            f=engine.score_file(S/'base'/control,m,i)
            with exclusive(f):
                if not f.exists():
                    keys=[owner(m,r) for r in group]
                    trail=fast if m in MAIN else paths
                    raw,tt=engine.timed(b,systems[m].reader.score,images,trail,keys)
                    obs=engine.observations(group,'unmarked',images,trail,raw)
                    rt={'read':tt}
                    if m in MAIN:
                        rt['invert']=dt
                    sig=stamp('base',m)
                    payload=engine.record(m,systems[m].variant,group,sig,obs,{'unmarked':rt})
                    engine.validate(payload,m,systems[m].variant,group,sig,null=True)
                    save_once(f,payload)
                obs=info('base',m,i,control=control)['scores']
                if m in MAIN:
                    ref=info('base',T,i,control=control)['scores']
                    assert [v['query'] for v in ref]==[v['query'] for v in obs]
                for v in obs:
                    outcome(m,v['raw'])
        if i%20==16 or i==lo:
            print('controls',control,methods,i+4,round(time.monotonic()-start,1),flush=True)
    print('complete',control,methods,lo,stop,flush=True)

def align(part,methods,rows):
    clip=quality.Clip()
    for j in range(0,len(rows),4):
        group=rows[j:j+4]
        i=group[0]['position']
        src=clip.embed(text=[r['text'] for r in group])
        tgt=clip.embed(text=[r['target'] for r in group])
        for m in methods:
            path=quality.file(root(part,m),m,i)
            key=stamp(part,m)
            v=recipe() if m in MAIN else None
            if m not in ORIGINAL[part]:
                with exclusive(path):
                    if not path.exists():
                        points=quality.measure(clip,root(part,m),m,group,key,v,src,tgt)
                        quality.verify(points,group,m,key)
                        save_once(path,points)
            quality.verify(load(path),group,m,key)
        if i%20==16 or i==rows[0]['position']:
            print('align',part,methods,i+4,flush=True)
    print('complete',part,methods,len(rows),flush=True)

def main():
    os.umask(0o077)
    args=argparse.ArgumentParser()
    args.add_argument('stage',choices=['signed','negative','calibration','align'])
    args.add_argument('part',choices=['base','fresh'])
    args.add_argument('lo',type=int)
    args.add_argument('hi',type=int)
    args.add_argument('methods',nargs='+',choices=MAIN+EXTERNAL)
    args.add_argument('--wait',type=int,default=21600)
    q=args.parse_args()
    confirm()
    assert q.lo%4==q.hi%4==0 and 0<=q.lo<q.hi<=(500 if q.stage in ['signed','align'] else 1000)
    assert len(set(q.methods))==len(q.methods)
    if q.stage in ['signed','align']:
        rows=table(q.part)[q.lo:q.hi]
        assert all(len({owner(m,r) for r in rows[i:i+4]})==1 for i in range(0,len(rows),4) for m in q.methods)
        for m in q.methods:
            stamp(q.part,m)
    else:
        assert q.part=='base' and len(negative(q.stage))==1000
    print('selected',q.stage,q.part,q.lo,q.hi,q.methods,flush=True)
    engine.ready(q.wait)
    if q.stage=='align':
        return align(q.part,q.methods,rows)
    b=LiteBackend(Assets.from_env(transfer=q.stage=='signed'))
    if q.stage=='signed':
        return signed(q.part,q.methods,rows,b)
    nulls(q.stage,q.methods,q.lo,q.hi,b)

if __name__=='__main__':
    main()
