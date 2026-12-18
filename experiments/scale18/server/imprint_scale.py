"""Extend the paired panel without changing the published Imprint-F solver or its hyperparameters."""
import os,time,argparse,gc
import numpy as np
from design import *
from run_scale import exclusive
from experiments.budget import imprint,imprint_eval
from experiments.frontier.controls import natural,pixel_digest
from experiments.frontier.run import read_cache
from experiments.frontier.recover import save
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend
from PIL import Image

I=S/'imprint'
EARLY=tuple(imprint.STARTS)
assert list(EARLY)==BLOCKS[:4] and imprint.STEPS==50 and imprint.LR==0.01

def pair(first):
    assert first in BLOCKS
    return [(i,i//20+25*(i%20)) for i in range(first,first+4)]

def reused(m,i):
    return m in imprint.METHODS and i in EARLY

def file(m,i):
    if reused(m,i):
        return imprint.result_file(B,m,i)
    return I/'images'/m/f'{i:04d}.npz'

def get_rgb(m,i):
    assert m in IMPRINT and i in BLOCKS
    if reused(m,i):
        assert pair(i)==imprint.indices(i)
        return imprint.material(B,m,i)
    sig=stamp('base',m)
    f=engine.pixels(root('base',m)/'test',m,i,sig)/'clean.npz'
    with np.load(f,allow_pickle=False) as z:
        orig=[Image.fromarray(x) for x in z['images']]
        assert str(z['signature'])==sig and z['pixels'].tolist()==pixel_digest(orig)
    r=negative('negative')
    covers=[]
    for p,n in pair(i):
        assert r[n]['dataset']=='natural' and r[n]['key']==table('base')[p]['key']
        covers.append(natural(Path(os.environ['PILOTBIND_NULL_IMAGES']),r[n]))
    inputs=dict(plan=digest(snapshot()),method=m,first=i,signature=sig,source=pixel_digest(orig),cover=pixel_digest(covers))
    assert len(set(inputs['source']+inputs['cover']))==8
    return orig,covers,inputs

def generate(methods,starts,wait):
    requests=[]
    for i in starts:
        for m in (methods if (i//20)%2==0 else methods[::-1]):
            if reused(m,i):
                assert file(m,i).exists()
            else:
                requests.append((m,i))
    # The only inputs to the authors' pipeline are the released RGB images and covers.
    assert all(engine.score_file(root('base',m)/'test',m,i).exists() for m,i in requests)
    if not requests:
        return
    engine.ready(wait)
    solver=imprint.PublishedImprint(B)
    for m,i in requests:
        refs,covers,inputs=get_rgb(m,i)
        f=file(m,i)
        with exclusive(f):
            if not f.exists():
                started=time.monotonic()
                outputs=solver.generate(refs,covers)
                elapsed=time.monotonic()-started
                assert len(outputs)==4
                save(f,inputs=digest(inputs),pixels=pixel_digest(outputs),
                     images=np.stack([np.asarray(x) for x in outputs]),time=elapsed,steps=imprint.STEPS)
            outputs,elapsed=imprint.restored(f,inputs)
            imprint.quality(covers,outputs)
        print('complete',m,i,round(elapsed,2),flush=True)

def read_path(m,i):
    return I/'scores'/m/f'{i:04d}.json.gz'

def read(m,starts,backend):
    model=system(m,backend)
    for i in starts:
        _,covers,inputs=get_rgb(m,i)
        outputs,elapsed=imprint.restored(file(m,i),inputs)
        output=read_path(m,i)
        with exclusive(output):
            if not output.exists():
                rows=table('base')[i:i+4]
                paths,raw=model.read(outputs,[owner(m,r) for r in rows])
                obs=engine.observations(rows,'imprint',outputs,paths,raw)
                assert len(obs)==4
                save_once(output,dict(source=digest(inputs),scores=obs,device=engine.runtime_id()))
            v=load(output)
            assert v['source']==digest(inputs) and [x['query'] for x in v['scores']]==pixel_digest(outputs)
            print('verified',m,i,''.join(outcome(m,x['raw']) for x in v['scores']),flush=True)

def results(m,starts):
    earlier=load(B/'imprint/paired.json')['methods']
    data=[]
    for i in starts:
        _,covers,inputs=get_rgb(m,i)
        out,elapsed=imprint.restored(file(m,i),inputs)
        qual=imprint.quality(covers,out)
        readings=load(read_path(m,i))
        assert readings['source']==digest(inputs)
        sc=readings['scores']
        original=info('base',m,i)['scores'][:4]
        assert inputs['source']==[a['query'] for a in original]
        assert [a['query'] for a in sc]==pixel_digest(out)
        for j,(p,n) in enumerate(pair(i)):
            src=original[j]
            neg=info('base',m,n-n%4,control='negative')['scores'][n%4]
            assert neg['position']==n and neg['query']==inputs['cover'][j]
            assert src['position']==sc[j]['position']==p and sc[j]['task']=='imprint'
            assert table('base')[p]['key']==negative('negative')[n]['key']
            assert sc[j]['query'] not in (src['query'],neg['query'])
            same=sc[j]['raw']['index_hat']==table('base')[p]['issue']
            entry=dict(position=p,cover_position=n,source=src['query'],cover=neg['query'],query=sc[j]['query'],
                       clean_label=outcome(m,src['raw']),cover_label=outcome(m,neg['raw']),label=outcome(m,sc[j]['raw']),
                       decoded=sc[j]['raw']['index_hat'] is not None,same_id=bool(same),**qual[j],
                       attack_seconds_per_image=elapsed/4)
            if reused(m,i):
                old=next(x for x in earlier[m]['rows'] if x['position']==p)
                assert entry==old, (m,p,[k for k in entry if entry[k]!=old[k]])
            data.append(entry)
    assert all(len({x[k] for x in data})==len(data) for k in ('source','cover','query'))
    return data

def main():
    os.umask(0o077)
    ap=argparse.ArgumentParser()
    ap.add_argument('op',choices=['generate','read','results','check'])
    ap.add_argument('lo',type=int)
    ap.add_argument('hi',type=int)
    ap.add_argument('methods',nargs='+',choices=IMPRINT)
    ap.add_argument('--wait',type=int,default=21600)
    a=ap.parse_args()
    assert 0<=a.lo<a.hi<=25 and len(a.methods)==len(set(a.methods))
    starts=BLOCKS[a.lo:a.hi]
    confirm()
    imprint.dependencies(B)
    assert load(B/'imprint/plan.json')==imprint.plan()
    print('Imprint-F',a.op,a.methods,starts,flush=True)
    if a.op=='generate':
        generate(a.methods,starts,a.wait)
    if a.op=='read':
        engine.ready(a.wait)
        import torch
        b=LiteBackend(Assets.from_env())
        for m in a.methods:
            read(m,starts,b)
            gc.collect()
            torch.cuda.empty_cache()
    if a.op=='check':
        covers=[]
        for m in a.methods:
            pp=[get_rgb(m,i)[2] for i in starts]
            assert all(info('base',m,i)['scores'][j]['query']==pp[z]['source'][j] for z,i in enumerate(starts) for j in range(4))
            cc=[h for p in pp for h in p['cover']]
            assert len(set(cc))==len(cc) and (not covers or covers==cc)
            covers=cc
            print('paired',m,len(cc),flush=True)
    if a.op=='results':
        rows={m:results(m,starts) for m in a.methods}
        assert len({tuple(x['cover'] for x in r) for r in rows.values()})==1
        for m,r in rows.items():
            print('Imprint',m,len(r),{k:sum(x['label']==k for x in r) for k in 'WFUN'},sum(x['same_id'] for x in r))
        if starts==BLOCKS and set(a.methods)==set(IMPRINT):
            save_once(I/'audit.json.gz',{'design':digest(snapshot()),'rows':rows})
    print('finished',a.op,a.methods,flush=True)

if __name__=='__main__':
    main()
