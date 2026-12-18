"""Mechanical sanity check of the sign codec alone, before diffusion, with native randomization."""
import os
from collections import Counter
from design import *
from sign_audit import expected

def run():
    confirm()
    result=[]
    for part in ('base','fresh'):
        seen={}
        for m in MAIN:
            out=[]
            for i in BLOCKS:
                rows=table(part)[i:i+20]
                k=owner(m,rows[0])
                c=codec(m,k)
                for r in rows:
                    assert owner(m,r)==k
                    p=r['position']
                    sent,code=expected(m,k,r)
                    v=c.decode_blind(sent)
                    good=v['index_hat']==r['issue']
                    diff=int(np.sum(sent!=v['sigma_hat'])) if good else None
                    flips=int(np.sum(sent!=code))
                    impl=None if m==T else c.impl.code
                    before=0 if impl is None else impl.noise*impl.n/16384
                    out.append(dict(panel=part,method=m,position=p,match=bool(good),errors=diff,flips=flips,expected=before))
                    seen.setdefault(p,[]).append(c.k_prng)
            print(part,m,len(out),sum(r['match'] for r in out),round(100*out[0]['expected'],4),
                  round(100*sum(r['flips'] for r in out)/(len(out)*16384),4),
                  round(100*np.mean([r['errors']/16384 for r in out if r['match']]),4),flush=True)
            result.extend(out)
        assert len(seen)==500 and all(len(v)==3 and len(set(v))==1 for v in seen.values())
    save_once(S/'codec_control.json.gz',dict(design=digest(snapshot()),rows=result))
if __name__=='__main__':
    os.umask(0o077)
    run()
