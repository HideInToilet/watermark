"""Published Imprint-F measurements. The original optimizer makes all updates.
The 50th and 100th step snapshots are a read-only record of the same run.
"""
from native_design import *
from experiments.budget import imprint
from experiments.frontier.controls import natural
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend
from pilotbind.recovery.inversion import Inverter
from unittest.mock import patch
from collections import Counter

OUT=N/'imprint'
KEYS=tuple(range(25))
HIST=tuple(20*k+j for k in KEYS for j in range(4))
EARLY=tuple(HIST[:16])
PRIMARY=tuple(20*k for k in range(4,24))
SHORT=tuple(j for j in HIST if j not in EARLY and j not in PRIMARY)
ASSERTED=(50,100,150)
MAIN_IMP=(TW,SB,T)

def cover_idx(j):
    assert j in HIST
    return j//20+25*(j%20)
def cover(j):
    r=negative('negative')[cover_idx(j)]
    assert r['dataset']=='natural' and r['key']==row(j)['key']
    return natural(Path(os.environ['PILOTBIND_NULL_IMAGES']),r)

def policy():
    assert len(EARLY)==16 and len(PRIMARY)==20 and len(SHORT)==64 and set(EARLY+PRIMARY+SHORT)==set(HIST)
    assert all(row(j)['dataset']=='val' and j in ALL for j in PRIMARY)
    assert sorted(cover_idx(j) for j in HIST)==list(range(100))
    assert imprint.STEPS==50 and imprint.LR==.01
    imprint.dependencies(B)
    return dict(parent=identity(),revision=imprint.REVISION,source=imprint.UPSTREAM,
     full=list(PRIMARY),extra=list(SHORT),existing=list(EARLY),cover={str(j):cover_idx(j) for j in HIST},
     hd='SD 2.1, public Imprint-F, DDIM50, Adam 0.01, empty prompt, no mask, no verification feedback, same 20 natural COCO val covers. The first COCO image in each of blocks 4 to 23. One sample per key. Report 50/100/150 on the same optimization path. The 20-source comparison is smaller than the aggregate of the papers.',
     expanded='Prior 100-pair experiment for PilotBind and the single encoder Tripwire. RGB identity required to reuse a 50-update snapshot. Retain all previous 16 and all 84 additional pairs, read separately at their existing native thresholds and prior inversion settings.',
     methods=list(MAIN_IMP),steps=list(ASSERTED))
@functools.lru_cache(None)
def stamp_impact():
    s=policy()
    assert load(OUT/'protocol.json')==s
    return digest(s)

def legacy_rgb(m,j):
    assert m in (T,TW)
    i=j-j%20
    from imprint_scale import get_rgb
    x,_,meta=get_rgb(m,i)
    assert meta['source'][j%20]==info('base',m,i)['scores'][j%20]['query']
    return x[j%20]

def prior_image(m,j):
    i=j-j%20
    x,c,a=imprint.material(B,m,i)
    out,dt=imprint.restored(imprint.result_file(B,m,i),a)
    k=j%20
    assert pixel_digest([c[k]])==pixel_digest([cover(j)])
    return out[k],dt/4

def inputs(m,j,p):
    if p=='article':return fetch(m,j,'clean')[0],cover(j)
    return legacy_rgb(m,j),cover(j)

def file(p,m,j,n):
    return OUT/p/m/str(n)/f'{j:04d}.npz'

def restored(p,m,j,k):
    if p=='history' and j in EARLY:return prior_image(m,j)
    if p=='history' and j in PRIMARY:
        if pixel_digest([legacy_rgb(m,j)])==pixel_digest([fetch(m,j,'clean')[0]]):
            return restored('article',m,j,k)
    refs,cov=inputs(m,j,p)
    with np.load(file(p,m,j,k),allow_pickle=False) as z:
        im=Image.fromarray(z['rgb'])
        px=pixel_digest([refs,cov,im])
        assert len(set(px))==3 and str(z['identity'])==digest([stamp_impact(),p,m,j,k,px])
        return im,float(z['seconds'])

def save_results(p,m,ids,ref,covers,observed,timing):
    for k,imgs in observed.items():
        assert len(imgs)==len(ids)
        for j,img,orig,cov in zip(ids,imgs,ref,covers,strict=True):
            f=file(p,m,j,k)
            px=pixel_digest([orig,cov,img])
            a=digest([stamp_impact(),p,m,j,k,px])
            if not f.exists():
                f.parent.mkdir(exist_ok=True,parents=True)
                save(f,identity=a,rgb=np.asarray(img),seconds=timing[k]/len(ids))
            out,_=restored(p,m,j,k)
            assert pixel_digest([out])==[px[2]]

def generate(solver,p,m,batch):
    if p=='history':
        assert m in [T,TW]
    total=150 if p=='article' else 50
    ids=(PRIMARY if total==150 else SHORT)[4*batch:4*batch+4]
    assert len(ids)==4
    if all(file(p,m,j,total).exists() for j in ids):
        for j in ids:restored(p,m,j,total)
        return
    with exclusive(OUT/'locks'/p/m/f'{batch:02d}.packet'):
        ref,cov=map(list,zip(*(inputs(m,j,p) for j in ids),strict=True))
        assert len(set(pixel_digest(ref+cov)))==8
        # Record optimizer state without changing it or inspecting any predicted label.
        from torch.optim.optimizer import register_optimizer_step_post_hook
        observed={};timing={};snapshots={}
        counter=0
        start=time.monotonic()
        def inspect_step(optimizer,args,kwargs):
            nonlocal counter
            counter+=1
            if counter in ASSERTED and counter<total:
                param,=optimizer.param_groups[0]['params']
                snapshots[counter]=param.detach().clone()
                timing[counter]=time.monotonic()-start
        hook=register_optimizer_step_post_hook(inspect_step)
        try:
            with patch.object(imprint,'STEPS',total):
                y=solver.generate(ref,cov)
        finally:
            hook.remove()
        assert counter==total and len(y)==4
        timing[total]=time.monotonic()-start
        for k,z in snapshots.items():
            observed[k]=solver.lib.latent_to_pil(z,solver.pipe)
        observed[total]=y
        assert sorted(observed)==[s for s in ASSERTED if s<=total]
        save_results(p,m,ids,ref,cov,observed,timing)
        print('published Imprint-F',p,m,batch,len(ids),total,round(timing[total],2),flush=True)

def legacy_misses(m):
    return [j for j in PRIMARY if pixel_digest([legacy_rgb(m,j)])!=pixel_digest([fetch(m,j,'clean')[0]])]
def repair_history(solver,m):
    ids=legacy_misses(m)
    print('unshared',m,len(ids),flush=True)
    for start in range(0,len(ids),4):
        selected=ids[start:start+4]
        if all(file('history',m,j,50).exists() for j in selected):continue
        ref,cov=map(list,zip(*(inputs(m,j,'history') for j in selected),strict=True))
        u=time.monotonic()
        y=solver.generate(ref,cov)
        save_results('history',m,selected,ref,cov,{50:y},{50:time.monotonic()-u})

def results_path(p,m,i):
    return OUT/'decisions'/p/m/f'{i:04d}.json.gz'

def observed_record(p,m,j,step,raw,seconds):
    src,cv=inputs(m,j,p)
    img,dt=restored(p,m,j,step)
    hsrc,hcv,h=pixel_digest([src,cv,img])
    if p=='history':
        z=info('base',m,j-j%20)['scores'][j%20]
        assert hsrc==z['query'] and j==z['position']
        label=regular(m,z['raw'])
        k=cover_idx(j)
        c=info('base',m,k-k%4,control='negative')['scores'][k%4]
        assert c['query']==hcv
        was=regular(m,c['raw'])
    else:
        z=next(r for r in verify_scores(m,j-j%20) if r['position']==j and r['task']=='clean')
        assert z['query_hash']==hsrc
        label=z['label'];was=''
    return dict(group=p,method=m,position=j,block=j//20,step=step,cover_position=cover_idx(j),source=hsrc,cover=hcv,query=h,
             clean_label=label,cover_label=was,label=regular(m,raw),same_id=bool(raw['index_hat']==row(j)['issue']),
             decoded=raw['index_hat'] is not None,owner_matches=raw['matches'] if m==SB and raw['index_hat'] is not None else None,
             **imprint.quality([cv],[img])[0],attack_seconds_per_image=dt,verify_s=seconds)

def read_scores(p,m):
    domain=PRIMARY if p=='article' else HIST
    if m==SB:
        from native_sem import Author
        b=Author(21)
    else:
        b=LiteBackend(Assets.from_env())
        adapt=model_for(m,b)
        if m==TW and p=='article':inverter=Inverter(b)
    for i in range(0,len(domain),4):
        ids=domain[i:i+4]
        f=results_path(p,m,i)
        with exclusive(f):
            if f.exists():continue
            entries=[]
            for step in ASSERTED if p=='article' else (50,):
                imgs=[restored(p,m,j,step)[0] for j in ids]
                keys=[key_for(m,row(j)) for j in ids]
                u=time.monotonic()
                if m==SB:
                    raw=[]
                    for j,x,k in zip(ids,imgs,keys,strict=True):
                        z,_=b.endpoint(x,j,f'imprint{step}')
                        raw.extend(b.adapter.score([x],[{50:z}],[k]))
                elif m==TW and p=='article':
                    paths=[v for k in (0,2) for v in inverter.invert(imgs[k:k+2],100)]
                    raw=adapt.reader.score(imgs,paths,keys)
                else:
                    _,raw=adapt.read(imgs,keys)
                elapsed=(time.monotonic()-u)/4
                entries.extend(observed_record(p,m,j,step,r,elapsed) for j,r in zip(ids,raw,strict=True))
                print('verified',p,m,i,step,round(elapsed,3),flush=True)
            a=dict(stamp=stamp_impact(),data=entries)
            save_once(f,dict(**a,digest=digest(a)))
def export(p,methods):
    rows=[]
    used={}
    domain=PRIMARY if p=='article' else HIST
    for m in methods:
        for i in range(0,len(domain),4):
            z=load(results_path(p,m,i))
            assert z['stamp']==stamp_impact() and z['digest']==digest(dict(stamp=z['stamp'],data=z['data']))
            for r in z['data']:
                j=r['position']
                assert r['group']==p and m==r['method'] and j in domain[i:i+4]
                recon=restored(p,m,j,r['step'])[0]
                assert pixel_digest([*inputs(m,j,p),recon])==[r['source'],r['cover'],r['query']]
                assert used.setdefault(j,r['cover'])==r['cover']
                if j in EARLY and p=='history':
                    ref=next(v for v in load(B/'imprint/paired.json')['methods'][m]['rows'] if v['position']==j)
                    assert all(ref[k]==r[k] for k in ref),[k for k in ref if ref[k]!=r[k]]
                rows.append(r)
    assert len(used)==len(set(used.values()))==len(domain)
    assert len(rows)==len(set((r['method'],r['position'],r['step']) for r in rows))==len(domain)*len(methods)*(3 if p=='article' else 1)
    write_csv('imprint_article' if p=='article' else 'imprint',rows)
    print('published and checked',p,len(rows))

if __name__=='__main__':
    os.umask(0o077)
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['register','generate','verify','repair','report'])
    a.add_argument('cohort',choices=['article','history'])
    a.add_argument('methods',nargs='*')
    a.add_argument('--first',type=int,default=0)
    a.add_argument('--stop',type=int,default=1)
    arg=a.parse_args()
    if arg.action=='register':
        save_once(OUT/'protocol.json',policy())
        assert len(set(pixel_digest([cover(j) for j in HIST])))==100
        for j in EARLY:
            for m in (T,TW):prior_image(m,j)
        print('100 distinct covers',stamp_impact())
    else:
        p=arg.cohort;methods=arg.methods
        assert set(methods)<=set(MAIN_IMP if p=='article' else (T,TW)) and methods and len(set(methods))==len(methods)
        stamp_impact()
        if arg.action=='report':
            export(p,methods);sys.exit(0)
        engine.ready(21600)
        m,=methods
        if arg.action=='generate':
            assert 0<=arg.first<arg.stop<=(5 if p=='article' else 16)
            solver=imprint.PublishedImprint(B)
            for i in range(arg.first,arg.stop):generate(solver,p,m,i)
        if arg.action=='repair':
            assert p=='history'
            if legacy_misses(m):repair_history(imprint.PublishedImprint(B),m)
        if arg.action=='verify':read_scores(p,m)
        print('complete',arg.action,p,m,flush=True)
