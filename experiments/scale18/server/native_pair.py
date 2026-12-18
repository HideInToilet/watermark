"""Fresh, paired issuances. Tripwire uses the DINOv2+SemBind128 row of Table 7."""
import argparse,os,time,gc
from dataclasses import replace
from native_design import *
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend
from pilotbind.recovery.inversion import Inverter
from experiments.frontier.run import query
from collections import Counter

def series(m,ids):
    a=Assets.from_env(transfer=True)
    b=LiteBackend(a)
    proxy=LiteBackend(replace(Assets.from_env(transfer=True,instance_only=True),sd21=a.sd15))
    proxy.transfer=proxy.pipe
    assert proxy.assets.sd21==a.sd15 and proxy.transfer is proxy.pipe
    adapter=model_for(m,b)
    inv=Inverter(b) if m==TW else None
    start=time.monotonic()
    for i in ids:
        f=score_path(m,i)
        with exclusive(f):
            if f.exists():
                verify_scores(m,i);continue
            group=[row(j) for j in range(i,i+4)]
            keys=[key_for(m,r) for r in group]
            goals=[{**r,'target':wanted(r['position'])['text']} for r in group]
            issued=adapter.generate(group,keys)
            records=[]
            prior=release('base',m,i)['scores'][:4]
            for task in PUBLIC:
                if task=='clean':
                    images=issued
                else:
                    backend,method=(b,'reprompt_sd21') if task=='i2p21' else (proxy,OLD)
                    source=backend.invert(issued)
                    images=query(backend,None,goals,'pilotbind',method,issued,source)
                u=time.monotonic()
                if m==TW:
                    # Invert with 100 latent optimization steps followed by 50 DDIM steps.
                    traces=[val for j in (0,2) for val in inv.invert(images[j:j+2],100)]
                    raw=adapter.reader.score(images,traces,keys)
                else:
                    traces,raw=adapter.read(images,keys)
                dt=time.monotonic()-u
                for r,im,sc,tr,old in zip(group,images,raw,traces,prior,strict=True):
                    j=r['position']
                    h=save_rgb(m,j,task,im)
                    out=dict(position=j,task=task,query_hash=h,label=regular(m,sc),
                       same_id=int(sc.get('index_hat')==r['issue']),score=scalar(m,sc),
                       response_margin=sc.get('margin'),reference_matches=sc.get('gs_matches'),
                       same_clean=int(h==old['query']) if task=='clean' else None,verify_s=dt/4,
                       endpoint_hash=hash_bytes(np.ascontiguousarray(tr[50]).tobytes()))
                    records.append(out)
                print('paper',m,i,task,''.join(k['label'] for k in records[-4:]),round(dt,2),round(time.monotonic()-start,1),flush=True)
            assert len({r['query_hash'] for r in records})==12
            record(m,i,records)
    print('complete paired',m,len(ids)*4,round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('methods',nargs='+',choices=[T,TW])
    parser.add_argument('--first',type=int,default=0)
    parser.add_argument('--stop',type=int,default=50)
    parser.add_argument('--wait',type=int,default=21600)
    a=parser.parse_args()
    os.umask(0o077)
    assert 0<=a.first<a.stop<=50
    print('reference',identity(),flush=True)
    engine.ready(a.wait)
    for m in a.methods:
        series(m,BLOCKSTRIDE[a.first:a.stop])
        gc.collect()
        import torch
        torch.cuda.empty_cache()
