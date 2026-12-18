"""Remote evaluation of fixed public implementations and matched-score diagnostics."""
import time,os,argparse,gc
from unittest.mock import patch
from dataclasses import replace
from fair_design import *
from experiments.frontier.controls import load_batch,pixel_digest
from experiments.frontier.run import read_cache,digests,query,cache
from experiments.budget import controls
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend
from pilotbind.recovery.inversion import Inverter
from run_scale import exclusive

def check_rgb(p,m,i,t):
    im,path=read_cache(folder(p,m,i)/(t+'.npz'),arm_sig(p,m))
    data=release(p,m,i)
    points=[r for r in data['scores'] if r['task']==t]
    assert pixel_digest(im)==[r['query'] for r in points]
    assert digests(path)==[r['trace'] for r in points]
    return im,path

def signed(m,b,lo,hi):
    assert m in (SB,TW,SL)
    model=model_for(m,b)
    sig=arm_sig('fresh',m)
    with patch.object(engine,'master',fair_key):
        engine.execute(model,table('fresh')[lo:hi],base_dir('fresh',m)/'test',sig)

def export(tag,p,m,i,obs,dt,**fields):
    d=dict(design=digest(plan()),tag=tag,method=m,panel=p,first=i,device=engine.runtime_id(),
           scores=obs,elapsed=dt,**fields)
    save_once(extra(tag,p,m,i),{**d,'digest':digest(d)})

def null_set(p,m,lo,hi,b):
    rows=negative('negative') if p=='base' else unsigned_set()
    assert p!='base' or m==T
    start=time.monotonic()
    model=model_for(m,b)
    fifty=ResponseReader(b,recipe().recipe.strength) if m==T else None
    for i in range(lo,hi,4):
        group=rows[i:i+4]
        f=extra('null',p,m,i)
        with exclusive(f):
            if not f.exists():
                if p=='base':
                    images,paths=controls.unsigned(None,B,group)
                else:
                    images,paths=load_batch(F/'controls'/'null_test'/f'{i:04d}.npz',group)
                keys=[fair_key(m,r) for r in group]
                u=time.monotonic()
                if m in MAIN:
                    paths20=b.verification_path(images,20)
                    obs=engine.observations(group,'unmarked',images,paths20,model.reader.score(images,paths20,keys))
                else:
                    obs=engine.observations(group,'unmarked',images,paths,model.reader.score(images,paths,keys))
                if m==T:
                    obs+=engine.observations(group,'unmarked50',images,paths,fifty.score(images,paths,keys))
                export('null',p,m,i,obs,time.monotonic()-u)
            obs=load_extra('null',p,m,i)
            if p=='base':
                ref=load(engine.score_file(B/'negative',m,i))
                assert [v['query'] for v in ref['scores']]==[v['query'] for v in obs[:4]]
                assert [regular(m,v['raw']) for v in ref['scores']]==[regular(m,v['raw']) for v in obs[:4]]
        if i==lo or i%40==36:
            print('unsigned',p,m,i+4,round(time.monotonic()-start,2),flush=True)

def same_model_reprompt(p,m,b,lo,hi):
    # Basic Reprompt, Müller et al. CVPR 2025. The same published 1.5 surrogate
    # performs both parts. The original 2.1 -> 1.5 results remain in separate files.
    # query() is the unmodified public-method wrapper in the benchmark.
    assets=Assets.from_env(transfer=True,instance_only=True)
    proxy=LiteBackend(replace(assets,sd21=assets.sd15))
    proxy.transfer=proxy.pipe
    assert proxy.assets.sd21==assets.sd15==proxy.assets.sd15 and proxy.pipe is proxy.transfer
    model=model_for(m,b)
    start=time.monotonic()
    for i in range(lo,hi,4):
        f=extra(REP,p,m,i)
        with exclusive(f):
            if not f.exists():
                group=table(p)[i:i+4]
                originals,_=check_rgb(p,m,i,'clean')
                u=time.monotonic()
                paths=proxy.invert(originals)
                generated=query(proxy,None,group,'pilotbind',OLD,originals,paths)
                duration=time.monotonic()-u
                assert len(generated)==4
                inputs=pixel_digest(originals)
                assert not set(inputs)&set(pixel_digest(generated))
                keys=[fair_key(m,r) for r in group]
                traces,raw=model.read(generated,keys)
                obs=engine.observations(group,REP,generated,traces,raw)
                rgb=extra('rgb15',p,m,i).with_suffix('.npz')
                cache(rgb,digest(plan()),generated,traces)
                export(REP,p,m,i,obs,time.monotonic()-u,source=inputs,attack_s=duration,inversion=digests(paths))
            obs=load_extra(REP,p,m,i)
            assert [r['position'] for r in obs]==list(range(i,i+4))
            assert load(f)['source']==[x['query'] for x in release(p,m,i)['scores'][:4]]
        if i==lo or i%20==16:
            print('same-surrogate',p,m,i+4,round(time.monotonic()-start,1),flush=True)

def verification(p,m,b,lo,hi,tag):
    start=time.monotonic()
    if tag==TAG:
        assert m==T
        reader=ResponseReader(b,recipe().recipe.strength)
    else:
        assert tag==REREAD and m==TW and p=='base'
        reader=model_for(m,b).reader
        inv=Inverter(b)
    for i in range(lo,hi,4):
        if tag==REREAD and i not in SUBSET:
            continue
        f=extra(tag,p,m,i)
        with exclusive(f):
            if not f.exists():
                u=time.monotonic()
                group=table(p)[i:i+4]
                keys=[fair_key(m,r) for r in group]
                obs=[]
                for t in (*QUERY,REP):
                    if t!=REP:
                        images,_=check_rgb(p,m,i,t)
                    else:
                        images,_=read_cache(extra('rgb15',p,m,i).with_suffix('.npz'),digest(plan()))
                        assert pixel_digest(images)==[q['query'] for q in load_extra(REP,p,m,i)]
                    if tag==TAG:
                        tr=b.invert(images)
                    else:
                        tr=[z for j in (0,2) for z in inv.invert(images[j:j+2],100)]
                    data=reader.score(images,tr,keys)
                    obs.extend(engine.observations(group,t,images,tr,data))
                    if t=='clean':
                        wrong=[fair_key(m,r,True) for r in group]
                        bad=engine.observations(group,'wrong_key',images,tr,reader.score(images,tr,wrong))
                    if tag==REREAD:
                        print('VAE-100',m,p,i,t,round(time.monotonic()-u,1),flush=True)
                export(tag,p,m,i,obs+bad,time.monotonic()-u)
            v=load_extra(tag,p,m,i)
            assert len(v)==40
            if i==lo or i%20==16 or tag==REREAD:
                print('read',tag,p,m,i+4,round(time.monotonic()-start,2),flush=True)

def compare_clip(p,m,lo,hi):
    c=quality.Clip()
    for i in range(lo,hi,4):
        r=table(p)[i:i+4]
        source=c.embed(text=[x['text'] for x in r])
        target=c.embed(text=[x['target'] for x in r])
        v=recipe() if m in MAIN else None
        key=arm_sig(p,m)
        d=base_dir(p,m)
        f=quality.file(d,m,i)
        if p=='fresh' and not f.exists():
            with exclusive(f):
                record=quality.measure(c,d,m,r,key,v,source,target)
                quality.verify(record,r,m,key)
                save_once(f,record)
        quality.verify(load(f),r,m,key)
        rgb=extra('rgb15',p,m,i).with_suffix('.npz')
        images,tr=read_cache(rgb,digest(plan()))
        assert pixel_digest(images)==[q['query'] for q in load_extra(REP,p,m,i)]
        assert digests(tr)==[q['trace'] for q in load_extra(REP,p,m,i)]
        released,_=check_rgb(p,m,i,'clean')
        points=quality.alignment(c.embed(images=images),source,target,c.embed(images=released))
        sc=[dict(position=q['position'],task=REP,query=h,**v) for q,h,v in zip(r,pixel_digest(images),points,strict=True)]
        with exclusive(extra('clip15',p,m,i)):
            if not extra('clip15',p,m,i).exists():
                export('clip15',p,m,i,sc,0.)
        if i%40==36:
            print('alignment',m,p,i+4,flush=True)

def main():
    os.umask(0o077)
    ap=argparse.ArgumentParser()
    ap.add_argument('op',choices=['signed','null','sd15',TAG,REREAD,'quality'])
    ap.add_argument('p',choices=['base','fresh'])
    ap.add_argument('m',choices=(*FOUR,G,P))
    ap.add_argument('lo',type=int)
    ap.add_argument('hi',type=int)
    ap.add_argument('--wait',type=int,default=21600)
    a=ap.parse_args()
    assert a.lo%4==a.hi%4==0 and 0<=a.lo<a.hi<=(1000 if a.op=='null' else 500)
    verified()
    p,m,lo,hi=a.p,a.m,a.lo,a.hi
    if a.op not in ('signed','null'):
        for i in range(lo,hi,4):
            if a.op==REREAD and i not in SUBSET:
                continue
            release(p,m,i)
            if a.op in (REREAD,TAG,'quality'):
                load_extra(REP,p,m,i)
    if a.op=='signed':
        assert p=='fresh' and m in (SL,SB,TW)
    print('request',a,flush=True)
    engine.ready(a.wait)
    if a.op=='quality':
        compare_clip(p,m,lo,hi)
    else:
        # The VAE sensitivity uses batch two as in experiments.frontier.sensitivity.
        b=LiteBackend(Assets.from_env(transfer=a.op=='signed',instance_only=m==SL))
        if a.op=='signed':
            signed(m,b,lo,hi)
        elif a.op=='null':
            null_set(p,m,lo,hi,b)
        elif a.op=='sd15':
            same_model_reprompt(p,m,b,lo,hi)
        else:
            verification(p,m,b,lo,hi,a.op)
    print('complete',a.op,p,m,lo,hi,flush=True)

if __name__=='__main__':
    main()
