"""Offline reference diagnostic, restricted to already correctly decoded indices.
The oracle is unavailable to the deployed verifier. All official decisions stay unchanged.
"""
import os,sys,time
from design import *
from sign_audit import expected
from run_scale import exclusive
from experiments.frontier.run import read_cache,digests
from experiments.frontier.controls import pixel_digest
from pilotbind.lite.backend import LiteBackend
from pilotbind.images import Assets
from pilotbind.lite.response import features
from pilotbind.lite.projection import OrthogonalSketch
from pilotbind.lite.codec import scores
from pilotbind.recovery.multitime import states,recover,equalize
from pilotbind.recovery.verified import agreement

def measurement(x,k,frame,s,desc):
    sk=OrthogonalSketch(k.k_prng,frame.index)
    ref=sk.reference(s)
    fused=equalize(x,ref)
    read=scores(fused,sk,s,desc,recipe().recipe.strength)
    raw=dict(index_hat=frame.index,view=frame.view,fused=read)
    if read:
        a=features(read,x,ref)
        raw.update(response=a.tolist(),margin=recipe().response.resolve().margin(a))
    return raw

def evaluate(backend,part,m,i):
    rows=table(part)[i:i+4]
    d=info(part,m,i)
    k=owner(m,rows[0])
    reader=codec(m,k)
    truth=[expected(m,k,r)[0] for r in rows]
    folder=engine.pixels(root(part,m)/'test',m,i,stamp(part,m))
    readings=[]
    for j,t in enumerate(QUERY):
        obs=d['scores'][j*4:j*4+4]
        images,traces=read_cache(folder/(t+'.npz'),stamp(part,m))
        assert [x['query'] for x in obs]==pixel_digest(images) and [x['trace'] for x in obs]==digests(traces)
        xs=[states(q) for q in traces]
        frames=[recover(reader,x) for x in xs]
        idx=[h for h,f in enumerate(frames) if f is not None]
        feat=backend.features([images[h] for h in idx]) if idx else []
        desc=dict(zip(idx,feat,strict=True))
        for h,(r,v,x,f) in enumerate(zip(rows,obs,xs,frames,strict=True)):
            raw=v['raw']
            assert (None if f is None else f.index)==raw['index_hat']
            actual=outcome(m,raw)
            matched=raw['index_hat']==r['issue']
            a=dict(pos=r['position'],task=t,match=matched,observed=actual,oracle=actual,comparison=False)
            if matched:
                again=measurement(x,reader,f,f.signs,desc[h])
                best=measurement(x,reader,f,truth[h],desc[h])
                assert again['view']==raw['view']
                repro=outcome(m,again)
                a.update(comparison=True,replay=repro,oracle=outcome(m,best),
                         ref_errors=int((f.signs!=truth[h]).sum()),
                         margin_original=raw.get('margin'),margin_replay=again.get('margin'),margin_exact=best.get('margin'),
                         content_replay=agreement(again['fused']) if again['fused'] else None,
                         content_exact=agreement(best['fused']) if best['fused'] else None)
                if m==T:
                    assert again==best
            readings.append(a)
    return {'scores':d['digest'],'rows':readings}

def run(part,lo,hi,methods):
    confirm()
    assert set(methods)<=set(MAIN) and lo%4==hi%4==0 and 0<=lo<hi<=500
    assert all(engine.score_file(root(part,m)/'test',m,i).is_file() for i in range(lo,hi,4) for m in methods)
    engine.ready(21600)
    backend=LiteBackend(Assets.from_env())
    start=time.monotonic()
    tally={m:[0,0,0] for m in methods}
    for i in range(lo,hi,4):
        for m in methods:
            f=S/'oracle'/part/m/f'{i:04d}.json.gz'
            with exclusive(f):
                if not f.exists():
                    save_once(f,evaluate(backend,part,m,i))
                report=load(f)
                assert report['scores']==info(part,m,i)['digest']
                for a in report['rows']:
                    if a['comparison']:
                        tally[m][0]+=1
                        tally[m][1]+=int(a['replay']!=a['observed'])
                        tally[m][2]+=int((a['replay']=='W')!=(a['oracle']=='W'))
        if i==lo or i%20==16:
            print('reference diagnostic',part,i+4,tally,round(time.monotonic()-start,2),flush=True)
    print('complete',part,lo,hi,methods,tally)

if __name__=='__main__':
    os.umask(0o077)
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
