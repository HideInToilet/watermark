"""Independent consistency checks and paired summaries. Requires only the anonymized numeric export."""
import gzip,hashlib
from recount_scale import *

def preflight():
    s=read('sample_checks')
    assert len(s)==1000
    assert len({(v['panel'],v['position']) for v in s})==1000
    assert len({r[k] for k in ('source_hash','target_hash') for r in s})==2000
    for (p,b),rows in collect(s,['panel','block']).items():
        assert len(rows)==20 and set(int(r['position']) for r in rows)==set(range(20*int(b),20*int(b)+20))
        assert sum(r['dataset'].startswith('SDP') for r in rows)==10
        assert all(yes(r['same_sign_master']) and yes(r['same_content_seed']) and yes(r['wrong_key_distinct']) for r in rows)
    with gzip.open(D/'codec_control.json.gz','rt',encoding='utf8') as f: raw=json.load(f)
    pts=raw['rows'];assert len(pts)==3000
    assert len({(r['panel'],r['position'],r['method']) for r in pts})==3000
    summaries=[]
    for p in PANELS:
        for m in MAIN:
            q=[r for r in pts if r['method']==m and (r['panel']==p or p=='both')]
            ok=[r for r in q if r['match']]
            assert len(q)==(1000 if p=='both' else 500) and len(ok)==len(q)
            summaries.append(dict(panel=p,method=m,n=len(q),correct=len(ok),
                       unchanged=sum(r['errors']==0 for r in ok),estimated_bit_error=pc(sum(r['errors'] for r in ok),len(ok)*16384),
                       injected=pc(sum(r['flips'] for r in q),len(q)*16384),expected=round(100*avg(r['expected'] for r in q),6)))
    write('codec',summaries)
    old=read('point_proof');points=read('points')
    assert len(old)==22000 and len(points)==54
    tab={(v['method'],int(v['position']),v['task']):v for v in old}
    assert len(tab)==22000
    for row in points:
        m=row['method']
        if m in (T,TW):continue
        limit=int(row['threshold'])
        call=lambda j,t:int(tab[m,j,t]['matches'])>=limit and (m==SL or yes(tab[m,j,t]['detected']))
        ids=range(500) if row['panel']=='base' else [*range(124),*range(180,288),*range(360,428)]
        keep=[j for j in ids if row['dataset']=='all' or row['dataset']==tab[m,j,'clean']['dataset']]
        assert int(row['n'])==len(keep)
        assert all(sum(call(j,t) for j in keep)==int(row[t]) for t in TASKS)
        assert int(row['negative'])==sum(call(j,'unmarked') for j in range(1000))
        assert int(row['all8'])==sum(all(call(j,t) for t in BEN) and not any(call(j,t) for t in LEGACY) for j in keep)
    print('verified 1000 sources, raw codec controls and all 36 count-threshold cells')

def protocol():
    data=read('fair_cases');neg=read('fair_controls')
    p0=read('point_proof')
    base={(v['method'],int(v['position']),v['task']):v for v in p0}
    rules=json.loads((D/'scalar_thresholds.json').read_text(encoding='utf-8-sig'))
    cases,bank=start(data,FAIR,(*TASKS,REP[1]))
    summaries=read('points')
    for z in summaries:
        m=z['method']
        if z['threshold']!={T:'native',TW:'native',SL:'12',SB:'167'}[m]:continue
        ix=range(500) if z['panel']=='base' else [*range(124),*range(180,288),*range(360,428)]
        ids=[('base',i) for i in ix if z['dataset']=='all' or bank['base',i]==z['dataset']]
        assert int(z['n'])==len(ids)
        for t in TASKS:assert sum(cases[s,m,t]['label']=='W' for s in ids)==int(z[t])
        assert stats(cases,ids,m)[0]['joint']==int(z['all8'])
    neg_ix={(v['panel'],v['method'],int(v['position'])):v for v in neg}
    assert len(neg_ix)==8000 and len({r['query_hash'] for r in neg})==2000
    for r in data+neg:
        p,m,j=r['panel'],r['method'],int(r['position'])
        t=r.get('task','unmarked')
        if p=='base' and t!=REP[1]:
            q=base[m,j,t]
            assert r['query_hash']==q['query']
            if t!='unmarked':
                assert r['trace_hash']==q['trace']
                if m!=SL and t!='wrong_key': assert yes(r['same_id'])==yes(q['correct'])
        if t=='unmarked':
            assert r['query_hash']==neg_ix[p,T,j]['query_hash']
        if 'fixed50' in r and m!=T:
            assert (r['label']=='W')==yes(r['fixed50'])
        z=rules[m]['cutoff']
        assert yes(r['tuned50'])==(r['score50']!='' and float(r['score50'])>=z)
    print('verified original released images, native counts and frozen predictions')
    # Refit each scalar without using fresh labels. Count each source as a single unit.
    def v(row):return float(row['score50']) if row['score50'] else -math.inf
    report=[]
    for m in FAIR:
        q=rules[m]
        ix=sub(bank,'base')
        tasks=(*BEN,*REP)
        a=np.array([[v(cases[r,m,t]) for t in tasks] for r in ix])
        n=np.array([v(neg_ix['base',m,i]) for i in range(1000)])
        assert n.max()<q['cutoff']
        # A genuine pass occurs when the threshold does not exceed the score.
        # Both attacks fail when the threshold is greater than their maximum.
        low=a[:,:6].min(1); high=a[:,6:].max(1)
        u=np.unique(a[np.isfinite(a)])
        grids=np.r_[u[u>n.max()],math.nextafter(max(u[-1],n.max()),math.inf)]
        assert len(grids)==q['distinct']
        def rank(c):
            return (int(np.sum((low>=c)&(high<c))),-int((a[:,6:]>=c).sum()),int((a[:,:6]>=c).sum()),int((a[:,0]>=c).sum()),float(c))
        r=max(map(rank,grids))
        assert r==(q['all8'],-q['rewrites'],q['normal'],q['clean'],q['cutoff'])
        for p in ('base','fresh'):
            for domain in ('all','COCO','SDP'):
                ss=[s for s in sub(bank,p) if domain=='all' or bank[s].startswith('SDP')==(domain=='SDP')]
                for label,tt in [('clean',('clean',)),('edits',BEN[1:]),('normal',BEN),('rewrites',REP),('mixed',(LEGACY[1],)),('same15',(REP[1],)),('same21',(REP[0],))]:
                    obs=[cases[s,m,t] for s in ss for t in tt]
                    ans=dict(panel=p,method=m,domain=domain,group=label,n=len(obs),W=sum(k['label']=='W' for k in obs),
                        F=sum(k['label']=='F' for k in obs) if m in (T,TW) else '',
                        U=sum(k['label']=='U' for k in obs) if m in (T,TW) else '',
                        N=sum(k['label']=='N' for k in obs),id_available='',id_correct='',correct_W='',correct_F='',failed_id='',failed_verification='',passed_wrong_id='')
                    if m!=SL:
                        vec=[k for k in obs if yes(k['same_id'])]
                        ans.update(id_available=sum(yes(k['available']) for k in obs),id_correct=len(vec),
                            correct_W=sum(k['label']=='W' for k in vec),correct_F=sum(k['label']=='F' for k in vec) if m in (T,TW) else '',
                            failed_id=sum(k['label']!='W' and not yes(k['same_id']) for k in obs),
                            failed_verification=sum(k['label']!='W' for k in vec),passed_wrong_id=sum(k['label']=='W' and not yes(k['same_id']) for k in obs))
                        assert ans['failed_id']+ans['failed_verification']+ans['W']==len(obs)
                    report.append(ans)
    write('fair_stages',report)
    print('recomputed cutoffs using old inputs, with IDs distinct from authenticity')

def carriers():
    raw=read('dct_signs'); d,bank=start(raw,MAIN,TASKS)
    with gzip.open(D/'codec_control.json.gz','rt',encoding='utf8') as f:
        r=json.load(f)['rows']
    zero={((q['panel'],q['position']),q['method']):q for q in r}
    for r in raw:
        if r['task']!='wrong_key':assert int(r['flips'])==zero[sourcekey(r),r['method']]['flips']
    seq=[]; effects=[]
    for part in PANELS:
        ids=sub(bank,part)
        for name,tasks in [('benign',BEN),('rewrite',LEGACY)]+[(t,(t,)) for t in (*BEN,*LEGACY)]:
            for m in MAIN:
                v=[d[s,m,t] for s in ids for t in tasks]
                same=[r for r in v if yes(r['correct'])]
                absent=[r for r in v if not yes(r['decoded'])]
                wrong=[r for r in v if yes(r['decoded']) and not yes(r['correct'])]
                assert len(v)==len(same)+len(absent)+len(wrong)
                a=dict(panel=part,method=m,task=name,n=len(v),missing=len(absent),wrong_id=len(wrong),correct=len(same),
                    correct_W=sum(r['label']=='W' for r in same),correct_F=sum(r['label']=='F' for r in same),
                    correct_U=sum(r['label']=='U' for r in same),accepted_wrong=sum(r['label']=='W' for r in wrong),
                    correct_reject=sum(r['label']!='W' for r in same),
                    raw_error=pc(sum(int(r['raw_errors']) for r in v),16384*len(v)),
                    reference_error=pc(sum(int(r['errors']) for r in same),16384*len(same)),
                    ideal_reference=pc(sum(zero[sourcekey(r),m]['errors'] for r in same),16384*len(same)),
                    exact=sum(int(r['errors'])==0 for r in same),endpoints=sum(r['view']=='endpoint' for r in same))
                seq.append(a)
                if m==T:continue
                for field in (('label','simple57','refit') if part=='fresh' else ('label',)):
                    full=[(d[s,T,t],d[s,m,t]) for s in ids for t in tasks]
                    matches=[(x,y) for x,y in full if yes(x['correct']) and yes(y['correct'])]
                    accepted=lambda row: row['label']=='W' if field=='label' else yes(row[field])
                    flags=Counter((accepted(x),accepted(y)) for x,y in matches)
                    allflags=Counter((accepted(x),accepted(y)) for x,y in full)
                    effects.append(dict(panel=part,method=m,task=name,decision=field,n=len(full),both_id=len(matches),both_W=flags[1,1],neither_W=flags[0,0],
                        only_T=flags[1,0],only_other=flags[0,1],net_both_id=flags[1,0]-flags[0,1],net_all=allflags[1,0]-allflags[0,1],
                        net_except_both=(allflags[1,0]-allflags[0,1])-(flags[1,0]-flags[0,1])))
    write('carrier_stages',seq);write('both_ids',effects)
    print('matched-ID decomposition and clean codec controls verified')

def ablation():
    old=read('features_readout'); select=read('descriptor_release')
    cells=('sscd','dinov2','local_grid','phys_lf')
    d={(int(r['position']),r['task']):r for r in old if r['panel']=='fresh'}
    raw={(int(r['position']),r['task']):r for r in read('dct_signs') if r['method']==T and r['panel']=='fresh'}
    assert len(d)==len(raw)==4500
    n=len(select)//36
    assert len(select)==36*n and 100<=n<=500 and n%20==0
    assert {int(r['position']) for r in select}==set(range(n))
    b={(int(r['position']),r['task'],r['omitted']):r for r in select}
    assert len(b)==n*36
    for (i,t,k),row in b.items():
        assert k in cells and row['full']==raw[i,t]['label'] and row['full']==d[i,t]['label']
        assert yes(row['read_only'])==yes(d[i,t]['minus_'+k])
        assert row['query_hash']==b[i,'clean',k]['query_hash'] if t=='wrong_key' else row['query_hash']!=raw[i,t]['query_hash']
    for i in range(n):
        assert len({b[i,'clean',k]['query_hash'] for k in cells}|{raw[i,'clean']['query_hash']})==5
    summaries=[];detail=[];tests=[]
    keys=[i//20 for i in range(n)]
    for mode in ('original','reader','reissued'):
        for k in (['all'] if mode=='original' else [*cells,'trajectory'] if mode=='reader' else cells):
            def get(i,t):
                if mode=='original':return raw[i,t]['label']
                if mode=='reader':return 'W' if yes(d[i,t]['minus_'+k]) else 'R'
                return b[i,t,k]['removed']
            def same(i,t):
                return yes(b[i,t,k]['id_ok']) if mode=='reissued' else yes(raw[i,t]['correct'])
            counts={t:Counter(get(i,t) for i in range(n)) for t in TASKS}
            for t in TASKS:
                detail.append(dict(mode=mode,omitted=k,task=t,n=n,W=counts[t]['W'],nonW=n-counts[t]['W'],
                        **{s:counts[t][s] if mode!='reader' else '' for s in 'FUN'},correct_id=sum(same(i,t) for i in range(n)) if t!='wrong_key' else ''))
            obs=dict(normal=[],joint=[],leaked=[],id6=[],f2=[])
            for i in range(n):
                ok=sum(get(i,t)=='W' for t in BEN);rw=sum(get(i,t)=='W' for t in LEGACY)
                obs['normal'].append(ok);obs['joint'].append(int(ok==6 and not rw));obs['leaked'].append(rw)
                obs['id6'].append(int(all(same(i,t) for t in BEN)))
                obs['f2'].append(int(all(get(i,t)=='F' for t in LEGACY)))
            total={key:sum(vals) for key,vals in obs.items()}
            if mode=='reader':total['f2']=''
            summaries.append(dict(mode=mode,omitted=k,n=n,**total,clean=counts['clean']['W'],edit=total['normal']-counts['clean']['W'],
                                rep21=counts[LEGACY[0]]['W'],rep15=counts[LEGACY[1]]['W'],wrong=counts['wrong_key']['W']))
            if mode=='original':
                ref=obs
                continue
            for field,scale in [('normal',6),('joint',1),('leaked',2)]:
                tests.append(paired(obs[field],ref[field],keys,scale*n,mode,k,'all',field))
    for mode in ('reader','reissued'):
        for f in ['normal','joint','leaked']:correct([r for r in tests if r['panel']==mode and r['metric']==f])
    write('ablation',summaries);write('ablation_detail',detail);write('ablation_pairs',tests)
    print('checked',len(b),'paired responses after four reissuances, and 5 reader masks')

def join():
    a=read('dct_signs');b=read('fair_cases')
    def fmt(rows):return {(r['panel'],r['position'],r['task']):(r['label'],r['query_hash'],r['trace_hash']) for r in rows if r['method']==T and r['task']!=REP[1]}
    assert fmt(a)==fmt(b) and len(fmt(a))==9000
    h=read('batch_digests')
    assert len({(r['panel'],r['method'],r['first']) for r in h})==1500
    assert all(int(r['probes'])==36 and bool(r['same_model15'])==(r['method'] in FAIR) and bool(r['common50'])==(r['method']==T) for r in h)
    a=read('dct_null');b=read('fair_controls')
    def form(rr):return {(r['panel'],r['position']):(r['label'],r['query_hash']) for r in rr if r['method']==T and r['panel']!='calibration'}
    assert form(a)==form(b) and len(form(a))==2000
    base={(r['method'],r['position'],r['task']):r for r in read('fair_cases') if r['panel']=='base'}
    for r in read('paper_origin'):
        orig=base[r['method'],r['position'],r['task']]
        assert r['query_hash']==orig['query_hash'] and r['label']==orig['label'] and r['trace']==orig['trace_hash']
    for r in read('sem_decoder'):
        orig=base[SB,r['position'],r['task']]
        assert r['query_hash']==orig['query_hash'] and r['ddim']==orig['label'] and int(r['position'])%20<4
    native={(r['position'],r['task']):r for r in read('paper_cases') if r['method']==TW}
    for r in read('tw_native_reader'):
        y=native[r['position'],r['task']]
        assert r['query']==y['query_hash'] and r['after']==y['label'] and int(r['position'])%20<8
        assert yes(r['correct_after'])==yes(y['id_match'])
    print('verified shared inputs across studies, controls and inversion diagnostics')

if __name__=='__main__':
    parts={'preflight':preflight,'protocol':protocol,'carriers':carriers,'ablation':ablation,'join':join}
    for k in sys.argv[1:] or parts.keys():parts[k]()
