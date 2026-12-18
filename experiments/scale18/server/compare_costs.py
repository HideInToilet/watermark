"""Synchronized timing records from existing experiment batches. All values exclude storage and attacks."""
import os,sys
from fair_design import *
from fair_evidence import write_csv

def calibration():
    verified()
    meta=load(B/'protocol.json')
    cfg=meta['reference_points']
    cal=load(B/'calibrated.json')
    costs=meta['cost']
    checks=[]
    for m in FOUR:
        v=cfg.get(m)
        for kind in ('native','matched'):
            z=cal if m==T else v['null_counts'][kind]
            assert z['n']==1000 and z['pass']==z['generated']+z['natural']<=5
            cutoff=PUBLISHED[m] if kind=='native' or m in (T,TW) else v[kind]['minimum_matches']
            checks.append(dict(method=m,rule=kind,cutoff=cutoff,n=z['n'],unmarked=z['pass'],natural=z['natural'],generated=z['generated']))
    write_csv('prior_controls',checks)
    print(len(checks),costs['measure'])

def times():
    verified()
    out=[]
    for p in ['base','fresh']:
        for m in (*FOUR,G,P):
            for i in range(0,500,4):
                q=release(p,m,i) if m in FOUR else info(p,m,i)
                d=q['runtime']
                for t in QUERY:
                    y=d[t]
                    out.append(dict(panel=p,method=m,first=i,block=i//20,task=t,batch=4,
                              issued_ms=250*y['render'] if t=='clean' else '',verify_ms=250*y['verify'],
                              issue_peak_mib=round(y['issue_peak']/2**20,2) if t=='clean' else '',
                              verify_peak_mib=round(y['peak']/2**20,2),
                              reader_steps=20 if m in MAIN else 50,record=q['digest']))
    assert len(out)==12000
    write_csv('runtime',out)
    print('timing records',len(out))

if __name__=='__main__':
    os.umask(0o077)
    for k in sys.argv[1:]:{'calibration':calibration,'times':times}[k]()
