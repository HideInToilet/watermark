"""Numerical evidence for the controlled sign change, with retraining limited to the old panel."""
from collections import Counter
from dataclasses import asdict
import sys,os,math,functools
from fair_design import *
from fair_evidence import write_csv
from experiments.budget import response_fit,ablation
from experiments.frontier import quality as fq
from pilotbind.recovery.verified import agreement,READ_WEIGHTS,CHANNELS
from pilotbind.lite.response import response_decision

def control(part,m,i):
    if part=='base':
        return info(part,m,i,control='negative')['scores']
    return load_extra('null',part,m,i)[:4]

def true_ref(raw):
    return raw['index_hat'] is not None and raw.get('fused') and raw['fused']['signed']>=5 and raw['fused']['precision']>=3

def shadow(m):
    """Fit the identical registered objective for all sign layers, excluding fresh sources and all controls."""
    data=[]; y=[]; src=[]
    for i in range(0,500,4):
        batch=info('base',m,i)
        src.append(batch['digest'])
        for obs in batch['scores']:
            r=obs['raw']
            if obs['task'] in QUERY and 'response' in r:
                data.append(r['response'])
                y.append(obs['task'] in BENIGN)
    h=digest({'old':src,'labels':y,'model':'common-44'})
    model=response_fit.fit(np.asarray(data),np.asarray(y),h)
    save_once(S/'fit'/f'{m}.json',dict(used=len(y),fit=asdict(model),old=digest(src)))
    print('old fit',m,len(data),h,flush=True)
    return model

def refit_verdict(r,model):
    if not true_ref(r):return False
    s={**r,'margin':model.margin(r['response'])}
    return response_decision(s,.35,model)[0]=='W'

def feature_models():
    hist=load(B/'historical20.json.gz')
    assert digest(hist)=='b791676a00e570b2c9f336d3bd0dc944e6c4e5d0933d2cee9c613132c9653ccd'
    x,y,eligible,_=response_fit.unpack(hist)
    assert eligible.sum()==7985
    fit={}
    for k in [*CHANNELS,'trajectory','all']:
        cols=tuple(j for j in range(44) if (j<4 and CHANNELS[j]!=k) or (j>=4 and k!='trajectory'))
        w=np.array(READ_WEIGHTS)*np.array([z!=k for z in CHANNELS])
        w/=w.sum()
        fixed=response_fit.fit(ablation.mask(x[eligible],cols),y[eligible],recipe().response.fit_digest)
        fit[k]=(fixed,cols,w)
    return fit

def masked(r,model):
    if not true_ref(r):return False
    fit,cols,w=model
    z=np.array(r['response'])
    return bool(math.fsum(w*z[:4])>=.35 and fit.margin(ablation.mask(z[None,:],cols)[0])>=0)

def extract(part,m,lo,hi,model=None,variants=None):
    records=[];elapsed=[]
    for i in range(lo,hi,4):
        b=info(part,m,i)
        a=load(S/'signs'/part/m/f'{i:04d}.json.gz')
        assert b['digest']==a['scores']
        q={(v['pos'],v['task']):v for v in a['errors']}
        assert len(q)==32
        for t in QUERY:
            cost=b['runtime'][t]
            elapsed.append(dict(panel=part,method=m,first=i,block=i//20,task=t,
                issue_ms=cost['render']*250 if t=='clean' else '',verify_ms=cost['verify']*250,
                peak_mib=round(cost['peak']/1024**2,2),batch_n=4))
        for row in b['scores']:
            t=row['task']; j=row['position']
            r=row['raw']
            source=table(part)[j]
            idx=r['index_hat']
            label,reason=calibrated.verdict(r,recipe())
            h=q.get((j,t))
            if t!='wrong_key':
                assert h['matched']==(idx==source['issue']) and h['label']==label
            value=agreement(r['fused']) if r.get('fused') else None
            z=dict(panel=part,method=m,position=j,dataset=source['dataset'],block=j//20,task=t,
                decoded=int(idx is not None),correct='' if t=='wrong_key' else int(idx==source['issue']),
                label=label,reason=reason,view=r.get('view',''),content=value,margin=r.get('margin'),
                simple57=int(bool(true_ref(r) and value>=.57)),refit=int(refit_verdict(r,model)) if part=='fresh' and model is not None else '',
                query_hash=row['query'],trace_hash=row['trace'])
            for field in ['raw_errors','flips','errors','clean_errors','decode_ms']:
                z[field]='' if h is None else h[field]
            if variants is not None and m==T:
                for k,spec in variants.items():
                    z['minus_'+k]=int(masked(r,spec))
                assert z['minus_all']==(label=='W')
            records.append(z)
    return records,elapsed

def counts(rows):
    b=[v for v in rows if v['task'] in BENIGN]
    w=[v for v in rows if v['task'] in ATTACKS]
    good=[v for v in b if v['correct']]
    ids={v['position'] for v in b}
    n=len(ids)
    assert len(b)==6*n and len(w)==2*n
    key={(v['position'],v['task']):v for v in rows}
    ok=sum(all(key[i,t]['correct'] for t in BENIGN) for i in ids)
    joint=sum(all(key[i,t]['label']=='W' for t in BENIGN) and not any(key[i,t]['label']=='W' for t in ATTACKS) for i in ids)
    return dict(n=n,normal_id=len(good),id6=ok,normal=sum(q['label']=='W' for q in b),
       errors_percent=round(np.mean([v['errors'] for v in good])/16384*100,4),rewrites=sum(q['label']=='W' for q in w),all8=joint)

def collect():
    models={m:shadow(m) for m in MAIN}
    features=feature_models()
    table_rows=[]; cost_rows=[]; feat=[]; neg=[]
    for part in ('base','fresh'):
        for m in MAIN:
            records,elapsed=extract(part,m,0,500,models[m],features)
            if m==T:
                for r in records:
                    a={k:r[k] for k in ('panel','position','block','task','label')}
                    for k in features:a['minus_'+k]=r.pop('minus_'+k)
                    feat.append(a)
            print(part,m,counts(records),flush=True)
            table_rows+=records;cost_rows+=elapsed
    assert len(table_rows)==27000 and len(cost_rows)==6000 and len(feat)==9000
    write_csv('dct_signs',table_rows)
    write_csv('dct_cost',cost_rows)
    write_csv('features_readout',feat)

def nulls():
    models={m:shadow(m) for m in MAIN}
    data=[]
    for part in ['calibration','base','fresh']:
        for m in MAIN:
            z=[]
            for i in range(0,1000,4):
                r=info('base',m,i,control='calibration')['scores'] if part=='calibration' else control(part,m,i)
                for v in r:
                    j=v['position']
                    raw=v['raw']
                    a=(unsigned_set() if part=='fresh' else negative('negative' if part=='base' else 'calibration'))[j]
                    z.append(dict(panel=part,position=j,dataset=a['dataset'],method=m,decoded=int(raw['index_hat'] is not None),
                         label=outcome(m,raw),query_hash=v['query'],trace_hash=v['trace'],
                         refit=int(refit_verdict(raw,models[m])) if part=='fresh' else ''))
            assert len(z)==1000
            print(part,m,Counter(r['label'] for r in z))
            data+=z
    assert len(set((v['panel'],v['query_hash']) for v in data))==3000
    for part in ['calibration','base','fresh']:
        sub=[v for v in data if v['panel']==part]
        assert len({(v['position'],v['query_hash']) for v in sub})==1000
        print(part,'distinct traces',len({(v['position'],v['trace_hash']) for v in sub}))
    write_csv('dct_null',data)

def oracle():
    out=[]
    for part in ('base','fresh'):
        for m in (G,P):
            for i in range(0,500,4):
                rec=load(S/'oracle'/part/m/f'{i:04d}.json.gz')
                b=info(part,m,i)
                assert rec['scores']==b['digest']
                assert len(rec['rows'])==32
                for r,z in zip(rec['rows'],b['scores'][:32],strict=True):
                    assert r['pos']==z['position'] and r['task']==z['task'] and r['observed']==outcome(m,z['raw'])
                    a=dict(panel=part,method=m)
                    for k in ('pos','task','match','comparison','observed','replay','oracle','ref_errors',
                              'margin_original','margin_replay','margin_exact','content_replay','content_exact'):
                        a[k]=r.get(k,'')
                    out.append(a)
    write_csv('oracle',out)
    print('conditional',len(out),sum(z['comparison'] for z in out))
    print('replay disagreement',sum(q['replay']!=q['observed'] for q in out if q['comparison']))

def alignment():
    out=[]
    for part in ('base','fresh'):
        for m in MAIN:
            for i in range(0,500,4):
                loc=root(part,m)
                pts=quality.verify(load(quality.file(loc,m,i)),table(part)[i:i+4],m,stamp(part,m))
                raw={(q['position'],q['task']):q['query'] for q in info(part,m,i)['scores']}
                for r in pts:
                    assert raw[(r['position'],r['task'])]==r['query']
                    out.append(dict(panel=part,method=m,position=r['position'],task=r['task'],source=r['source'],
                                    target=r['target'],clean_image=r['clean_image'],query_hash=r['query']))
    assert len(out)==9000
    write_csv('dct_clip',out)
    print('paired alignment',len(out))

def preview():
    for p in ('base','fresh'):
        batch=0
        for i in range(0,500,4):
            if not all(engine.score_file(root(p,m)/'test',m,i).exists() for m in MAIN):break
            batch+=4
        print('available prefix',p,batch)
        for m in MAIN:
            if not batch: continue
            z=[x for i in range(0,batch,4) for x in info(p,m,i)['scores']]
            b=[v for v in z if v['task'] in BENIGN]
            w=[v for v in z if v['task'] in ATTACKS]
            raw={ (x['position'],x['task']): x['raw'] for x in z }
            hit=lambda i,t:raw[i,t]['index_hat']==table(p)[i]['issue']
            yes=lambda i,t:outcome(m,raw[i,t])=='W'
            print(m,sum(hit(j,t) for j in range(batch) for t in BENIGN),
                sum(all(hit(j,t) for t in BENIGN) for j in range(batch)),
                dict(Counter(outcome(m,v['raw']) for v in b)), dict(Counter(outcome(m,v['raw']) for v in w)),
                sum(all(yes(i,t) for t in BENIGN) and not any(yes(i,t) for t in ATTACKS) for i in range(batch)))

if __name__=='__main__':
    os.umask(0o077)
    verified()
    {'core':collect,'nulls':nulls,'oracle':oracle,'clip':alignment,'progress':preview}[sys.argv[1]]()
