"""Re-decode released trajectories after blind verification. No issued data enters its decision."""
import time,os,sys
import numpy as np
from design import (S,B,MAIN,T,G,P,TW,TP,BLOCKS,QUERY,BENIGN,table,owner,engine,codec,info,
                    stamp,root,confirm,load,save_once,digest,outcome)
from experiments.frontier.run import read_cache,digests
from experiments.frontier.controls import pixel_digest
from pilotbind.recovery.multitime import states,recover

def expected(m,k,r):
    c=codec(m,k)
    signs,clean,_=c.encode_signs(r['issue'],engine.reference_seeds(k,[r['seed']])[0])
    assert signs.shape==clean.shape==(16384,) and (np.abs(signs)==1).all()
    return signs,clean

def audit(part,m,j):
    assert m in MAIN
    rows=table(part)[j:j+4]
    batch=info(part,m,j)
    out=S/'signs'/part/m/f'{j:04d}.json.gz'
    if out.exists():
        a=load(out)
        assert a['scores']==batch['digest'] and len(a['errors'])==4*len(QUERY)
        return a['errors']
    k=owner(m,rows[0])
    assert all(owner(m,r)==k for r in rows)
    reader=codec(m,k)
    folder=engine.pixels(root(part,m)/'test',m,j,stamp(part,m))
    errors=[]
    # Only this offline diagnostic sees both the actual signs and the blinded output.
    truth=[expected(m,k,r) for r in rows]
    for z,t in enumerate(QUERY):
        im,tr=read_cache(folder/(t+'.npz'),stamp(part,m))
        rec=batch['scores'][4*z:4*z+4]
        assert [v['query'] for v in rec]==pixel_digest(im) and [v['trace'] for v in rec]==digests(tr)
        for r,path,sc,(sent,clean) in zip(rows,tr,rec,truth,strict=True):
            st=states(path)
            u=time.perf_counter()
            frame=recover(reader,st)
            elapsed=time.perf_counter()-u
            raw=sc['raw']
            assert (None if frame is None else frame.index)==raw['index_hat']
            assert (None if frame is None else frame.view)==raw.get('view')
            ok=frame is not None and frame.index==r['issue']
            emitted=int((sent!=clean).sum())
            ref=int((frame.signs!=sent).sum()) if ok else None
            clean_errors=int((frame.signs!=clean).sum()) if ok else None
            errors.append(dict(pos=r['position'],task=t,matched=bool(ok),flips=emitted,raw_errors=int((np.sign(st[-1].ravel())!=sent).sum()),
                               errors=ref,clean_errors=clean_errors,view=raw.get('view','none'),decode_ms=1000*elapsed,label=outcome(m,raw)))
    save_once(out,dict(scores=batch['digest'],errors=errors))
    return errors

if __name__=='__main__':
    os.umask(0o077)
    confirm()
    part,m,lo,hi=sys.argv[1:5]
    u=time.monotonic()
    allrows=[]
    for j in range(int(lo),int(hi),4):
        allrows.extend(audit(part,m,j))
        if j%20==16 or j==int(lo):
            b=[r for r in allrows if r['task'] in BENIGN]
            print('checked',part,m,len(b),sum(a['matched'] for a in b),
                  sum(a['errors'] or 0 for a in b),round(time.monotonic()-u,1),flush=True)
    print('complete',part,m,len(allrows),flush=True)
