"""Export paired outcomes and a single-score analysis with frozen base data cutoffs."""
import os,csv,math,sys
from collections import Counter
from fair_design import *
from experiments.frontier import quality as fq
from experiments.frontier.run import read_cache
from experiments.frontier.controls import pixel_digest
from experiments.budget import quality

def write_csv(name,rows):
    assert rows
    f=S/'csv'/(name+'.csv')
    with f.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def row_id(r):
    return r['position'],r['task']

def extract(p,m,*,subset=False):
    signed=[]
    null=[]
    for i in range(0,500,4):
        if subset and i not in SUBSET: continue
        rec=release(p,m,i)
        expected=rec['scores']+load_extra(REP,p,m,i)
        a={row_id(q):q for q in expected}
        assert len(a)==40
        alt={row_id(q):q for q in load_extra(TAG,p,m,i)} if m==T else a
        assert set(a)==set(alt)
        for key,r in a.items():
            j,t=key
            src=table(p)[j]
            q=alt[key]
            assert r['query']==q['query'] and i<=j<i+4
            label=regular(m,r['raw'])
            score=scalar(m,q['raw'])
            ref=regular(m,q['raw']) if m!=T else ('W' if score is not None and score>=.57 else 'N')
            if m in (SL,SB,TW):
                assert (label=='W')==(score is not None and score>=PUBLISHED[m])
            signed.append(dict(panel=p,block=j//20,dataset=src['dataset'],position=j,method=m,task=t,
                label=label,available=r['raw'].get('index_hat') is not None,
                same_id='' if m==SL or t=='wrong_key' else r['raw']['index_hat']==src['issue'],
                fixed50=ref=='W',score50=score,query_hash=r['query'],trace_hash=r['trace'],trace50_hash=q['trace']))
    if not subset:
        for i in range(0,1000,4):
            if p=='base' and m!=T:
                d=load(engine.score_file(B/'negative',m,i))
                x=engine.validate(d,m,None,negative('negative')[i:i+4],arm_sig(p,m),null=True)['scores']
            else:
                x=load_extra('null',p,m,i)
            for j,r in enumerate(x[:4]):
                q=x[j+4] if m==T else r
                assert r['position']==q['position']==i+j and r['query']==q['query']
                if p=='base' and m==T:
                    old=info('base',m,i,control='negative')['scores'][j]
                    assert old['query']==r['query'] and regular(m,old['raw'])==regular(m,r['raw'])
                src=(negative('negative') if p=='base' else unsigned_set())[i+j]
                null.append(dict(panel=p,method=m,block=(i+j)%25,dataset=src['dataset'],position=i+j,
                                 label=regular(m,r['raw']),score50=scalar(m,q['raw']),query_hash=r['query']))
    return signed,null

def array(rows,tasks):
    d={(r['position'],r['task']):r['score50'] for r in rows}
    assert len(rows)==len(d)==5000
    return np.array([[d[j,t] if d[j,t] is not None else -np.inf for t in tasks] for j in range(500)])

def choose(signed,neg):
    # Only the old releases and disjoint old controls enter this function.
    assert all(r['panel']=='base' for r in signed+neg) and len(neg)==1000
    x=array(signed,CANONICAL)
    n=np.array([r['score50'] if r['score50'] is not None else -np.inf for r in neg])
    vals=np.unique(np.concatenate((x.ravel(),n)))
    vals=vals[np.isfinite(vals)]
    choices=np.r_[vals,np.nextafter(vals[-1],np.inf)]
    choices=choices[choices>n.max()]
    assert len(choices)
    best=None
    for z in choices:
        y=x>=z
        joint=y[:,:6].all(1)&~y[:,6:].any(1)
        rank=(int(joint.sum()),-int(y[:,6:].sum()),int(y[:,:6].sum()),int(y[:,0].sum()),float(z))
        if best is None or rank>best:
            best=rank
    assert sum(n>=best[-1])==0
    return dict(cutoff=best[-1],all8=best[0],rewrites=-best[1],normal=best[2],clean=best[3],
                controls=len(neg),errors=0,distinct=len(choices),design=digest(plan()),old_scores=digest(signed),old_null=digest(neg))

def train():
    v={}
    for m in FOUR:
        rows,neg=extract('base',m)
        v[m]=choose(rows,neg)
        print(m,v[m]['cutoff'],v[m]['all8'],v[m]['rewrites'])
    save_once(Q/'scalar_thresholds.json',v)
    return v

def decide(row,z):
    a=row['score50']
    return bool(a is not None and a>=z)

def validate_observations(signed,neg,p):
    assert len(signed)==len(FOUR)*5000 and len(neg)==len(FOUR)*1000
    assert len({x['query_hash'] for x in neg})==1000
    assert len({(x['position'],x['query_hash']) for x in neg})==1000
    assert len({(v['method'],v['position'],v['task']) for v in signed})==len(signed)
    assert all(v['panel']==p for v in signed+neg)
    pix={(x['method'],x['position'],x['task']):x['query_hash'] for x in signed}
    for m in FOUR:
        for i in range(500):
            assert pix[m,i,'clean']==pix[m,i,'wrong_key']
            assert len({pix[m,i,t] for t in (*QUERY,REP)})==9
        assert len({pix[m,i,'clean'] for i in range(500)})==500

def report():
    rules=train()
    out=[]; controls=[]
    for p in ('base','fresh'):
        a=[]; b=[]
        for m in FOUR:
            signed,neg=extract(p,m)
            z=rules[m]['cutoff']
            for r in signed+neg:
                r['tuned50']=decide(r,z)
            a.extend(signed)
            b.extend(neg)
            real=[r for r in signed if r['task'] in CANONICAL]
            print(p,m,'native+cutoff',sum(r['label']=='W' for r in real),sum(r['tuned50'] for r in real),flush=True)
        validate_observations(a,b,p)
        out+=a;controls+=b
    assert len(set(r['query_hash'] for r in controls))==2000
    write_csv('fair_cases',out)
    write_csv('fair_controls',controls)
    save_once(S/'csv'/'scalar_thresholds.json',rules)

def decode100():
    records=[]
    for i in SUBSET:
        orig=release('base',TW,i)['scores']+load_extra(REP,'base',TW,i)
        data=load_extra(REREAD,'base',TW,i)
        a={row_id(x):x for x in orig}
        assert len(a)==len(data)==40
        for x in data:
            j,t=row_id(x)
            ref=a[j,t]
            assert x['query']==ref['query']
            r=table('base')[j]
            records.append(dict(position=j,dataset=r['dataset'],task=t,query=x['query'],block=j//20,
                   before=regular(TW,ref['raw']),after=regular(TW,x['raw']),
                   correct_before=ref['raw']['index_hat']==r['issue'],correct_after=x['raw']['index_hat']==r['issue']))
    assert len(records)==1000
    write_csv('tw_decoder100',records)
    print('verified',len(records))

def clip():
    z=[]
    for p in ('base','fresh'):
        for m in FOUR:
            for i in range(0,500,4):
                points=quality.verify(load(quality.file(base_dir(p,m),m,i)),table(p)[i:i+4],m,arm_sig(p,m))
                these=points+load_extra('clip15',p,m,i)
                index={row_id(x):x['query'] for x in release(p,m,i)['scores']+load_extra(REP,p,m,i)}
                for r in these:
                    assert index[row_id(r)]==r['query']
                    z.append(dict(panel=p,method=m,position=r['position'],task=r['task'],source=r['source'],target=r['target'],
                                  clean_image=r['clean_image'],query_hash=r['query']))
    write_csv('fair_clip',z)
    print('verified clip',len(z))

if __name__=='__main__':
    os.umask(0o077)
    verified()
    {'train':train,'report':report,'decoder100':decode100,'clip':clip}[sys.argv[1]]()
