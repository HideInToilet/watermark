"""Independent release and verification ablations on the disjoint panel.
The public test transforms and both standard benchmark rewrites are unchanged.
"""
from carrier_evidence import *
from run_scale import exclusive
from pilotbind.lite import projection
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend
from pilotbind.recovery.verified import REPORT
from unittest.mock import patch
from pathlib import Path
import argparse,time
D=S/'omitted'
NAMES=tuple(CHANNELS)
BASE=dict(projection.WEIGHTS)
assert tuple(BASE)==NAMES and np.isclose(sum(BASE.values()),1.)

def amplitudes(omitted):
    s=1.-BASE[omitted]
    return {k:0. if k==omitted else BASE[k]/s for k in NAMES}

def registration():
    verified()
    assert recipe().recipe.strength==1 and recipe().spectrum is None
    return dict(panel=NEW,source=digest(snapshot()),code=hash_bytes(Path(__file__).read_bytes()),
      order=list(NAMES),recipe=GOLD,weights=BASE,amplitudes={k:amplitudes(k) for k in NAMES},
      operation='At each preview, leave out one channel. Preserve coordinates, renormalize the other signal powers to one. Adjust the inverse amplitude on the remaining readouts, omit that column and renormalize the content floor weights. Train one masked reader per channel on the same 7985 historical observations only.',
      test='Fresh sources in order. Five original edits, SD2.1 inversion for both original Reprompt outputs. Exploratory, no claim of optimality. Original n=500, subsets by key index only.')
def scale_readout(raw,drop):
    if not true_ref(raw):return None
    # The shared reader divided by the full model's square-root power.
    # Correct each active coordinate to the power used for this issuance.
    scaled=np.array(raw['response'],float)
    for j,k in enumerate(NAMES):
        scaled[j]=0.0 if k==drop else np.clip(raw['fused'][k]*math.sqrt(1.-BASE[drop]),-1.,1.)
    return scaled

def omit_verdict(raw,drop,fitted):
    if raw['index_hat'] is None:return 'N'
    z=scale_readout(raw,drop)
    if z is None:return 'U'
    model,cols,w=fitted[drop]
    assert w[NAMES.index(drop)]==0 and NAMES.index(drop) not in cols
    q=math.fsum(z[:4]*w)
    margin=model.margin(z)
    if q<.35:return 'F'
    if margin<0:return 'F' if q<REPORT else 'U'
    return 'W'

def numerics():
    rng=np.random.default_rng(1103)
    from pilotbind.lite.projection import WIDTHS,OrthogonalSketch,parts
    from pilotbind.carrier import latent_to_dct
    from pilotbind.lite.codec import embed
    key=bytes(rng.integers(0,256,32,dtype=np.uint8))
    sketch=OrthogonalSketch(key,10)
    values={k:rng.normal(size=d) for k,d in WIDTHS.items()}
    signs=rng.choice([-1.,1.],size=16384)
    for k in NAMES:
        ww=amplitudes(k)
        assert math.isclose(sum(ww.values()),1.)
        with patch.object(projection,'WEIGHTS',ww):
            x=np.concatenate([math.sqrt(ww[channel])*v for channel,v in parts(values)])
            assert math.isclose(np.linalg.norm(x),1.,abs_tol=1e-6)
            assert math.isclose(np.linalg.norm(sketch.rotation.apply(x)),128.,rel_tol=1e-6)
            a=embed(sketch,signs,values,1.)
            v={**values,k:rng.normal(size=WIDTHS[k])}
            assert np.array_equal(a,embed(sketch,signs,v,1.))
        assert not np.array_equal(a,embed(sketch,signs,values,1.))
        assert dict(projection.WEIGHTS)==BASE
    assert recipe().steps==20
    print('verified four omitted coordinates, invariant to their value and same signal norm',flush=True)

def issue(lo,hi,wait):
    assert load(D/'plan.json')==registration()
    engine.ready(wait)
    b=LiteBackend(Assets.from_env(transfer=True))
    sy=system(T,b)
    sy.reader.model=None
    generate=sy.generate
    fitted=feature_models()
    for first in range(lo,hi,4):
        rows=table('fresh')[first:first+4]
        nt=(first//4)%4
        for k in NAMES[nt:]+NAMES[:nt]:
            path=engine.score_file(D,k,first)
            sig=digest([registration(),k])
            start=time.monotonic()
            with exclusive(path):
                if not path.exists():
                    def without(group,keys):
                        with patch.object(projection,'WEIGHTS',amplitudes(k)):
                            return generate(group,keys)
                    with patch.object(sy,'generate',without),patch.object(engine,'master',owner):
                        raw,tim=engine.signed_batch(sy,rows,engine.pixels(D,k,first,sig),retain=True)
                    data=engine.record(k,recipe(),rows,sig,raw,tim)
                    engine.validate(data,k,recipe(),rows,sig)
                    assert dict(projection.WEIGHTS)==BASE
                    save_once(path,data)
                a=engine.validate(load(path),k,recipe(),rows,sig)
                labels=[omit_verdict(r['raw'],k,fitted) for r in a['scores']]
            print('omission',k,first,''.join(labels),round(time.monotonic()-start,2),flush=True)
    print('complete omission',lo,hi,flush=True)

def report(lo,hi):
    plan=registration()
    assert load(D/'plan.json')==plan
    fitted=feature_models()
    data=[]
    for first in range(lo,hi,4):
        initial=info('fresh',T,first)['scores']
        ids=[{r['query']} for r in initial[:4]]
        for k in NAMES:
            r=load(engine.score_file(D,k,first))
            y=engine.validate(r,k,recipe(),table('fresh')[first:first+4],digest([plan,k]))
            for j,(v,a) in enumerate(zip(y['scores'],initial,strict=True)):
                i=v['position']
                assert a['position']==i and a['task']==v['task']
                if j<4:
                    assert v['query'] not in ids[j]
                    ids[j].add(v['query'])
                data.append(dict(position=i,dataset=table('fresh')[i]['dataset'],block=i//20,omitted=k,task=v['task'],
                    query_hash=v['query'],full=outcome(T,a['raw']),read_only=int(masked(a['raw'],fitted[k])),
                    removed=omit_verdict(v['raw'],k,fitted),id_ok=int(v['raw']['index_hat']==table('fresh')[i]['issue'])))
    assert len(data)==(hi-lo)*36
    write_csv('descriptor_release',data)
    print('release ablations verified',len(data))

if __name__=='__main__':
    os.umask(0o077)
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['register','run','report'])
    a.add_argument('lo',type=int,nargs='?',default=0)
    a.add_argument('hi',type=int,nargs='?',default=500)
    a.add_argument('--wait',type=int,default=21600)
    arg=a.parse_args()
    assert arg.lo%20==arg.hi%20==0 and 0<=arg.lo<arg.hi<=500
    if arg.mode=='register':
        numerics();save_once(D/'plan.json',registration())
    elif arg.mode=='run':issue(arg.lo,arg.hi,arg.wait)
    else:report(arg.lo,arg.hi)
