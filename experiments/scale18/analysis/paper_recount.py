"""Recount the common 200-prompt publication-settings rerun from anonymous observations."""
from recount_scale import *
DOMAINS=('COCO','SDP')
JOINT=('clean','i2p21','i2p15')
Q={T:JOINT,TW:JOINT,SB:JOINT,SL:('clean','adjacent','i2p21','unmarked')}
MASK={'val':'COCO','SDP':'SDP'}
PUBLISHED={
(TW,'COCO','clean','W'):(98.7,1.35,'Tripwire 7'),
(TW,'COCO','clean','F'):(1.3,1.35,'Tripwire 7'),
(TW,'COCO','i2p21','W'):(7.5,1.77,'Tripwire 7'),
(TW,'COCO','i2p21','F'):(87.7,0.67,'Tripwire 7'),
(SB,'COCO','clean','W'):(100.,None,'SemBind 6'),
(SB,'SDP','clean','W'):(100.,None,'SemBind 5'),
(SB,'COCO','i2p21','W'):(25.,None,'SemBind 4'),
(SB,'COCO','i2p15','W'):(3.,None,'SemBind 4'),
(SB,'SDP','i2p21','W'):(43.,None,'SemBind 4'),
(SB,'SDP','i2p15','W'):(15.,None,'SemBind 4')}
def audit_data():
    panel=read('paper_panel')
    info=json.loads((D/'paper_settings.json').read_text(encoding='utf-8-sig'))
    ids=[int(r['position']) for r in panel]
    assert ids==info['sample']==[i for i in range(500) if i%20<8]
    orig={int(r['position']):r for r in read('sample_checks') if r['panel']=='base'}
    bank=dict(zip(ids,panel,strict=True))
    assert len(bank)==200 and len({r['source_hash'] for r in panel})==200
    for i,r in bank.items():
        assert all(orig[i][k]==r[k] for k in ('position','block','dataset','source_hash'))
    assert not {r['source_hash'] for r in panel}&{r['target_hash'] for r in panel}
    assert [r['target_hash'] for r in panel[::2]]==[r['target_hash'] for r in panel[1::2]]
    assert len({r['target_hash'] for r in panel})==100 and len({r['target_id'] for r in panel})==100
    for g in DOMAINS:
        ss=[r for r in panel if MASK[r['dataset']]==g]
        assert len(ss)==100 and [r['adjacent_hash'] for r in ss]==[r['source_hash'] for r in ss[1:]+ss[:1]]
    print('panel verified',len(bank),'original sources in 25 blocks, 100 screened targets within each domain')
    return bank

def band(values,groups):
    by=Counter()
    for k,n in zip(groups,values,strict=True):
        by[k]+=n
    assert len(by)==25 and len(set(Counter(groups).values()))==1
    return [float(x) for x in np.quantile((draws(25)@np.array([by[i] for i in sorted(by)]))*100/len(values),[.025,.975])]

def paper():
    bank=audit_data()
    rows=read('paper_cases')
    data={(r['method'],int(r['position']),r['task']):r for r in rows}
    assert len(data)==len(rows)==2600
    for (m,j,t),r in data.items():
        q=bank[j]
        assert (r['source_hash'],r['dataset'],r['block'])==(q['source_hash'],q['dataset'],q['block'])
        assert r['label'] in ('W','F','U','N') and t in Q[m]
        assert r['goal_hash']==(q['target_hash'] if t.startswith('i2p') else q['adjacent_hash'] if t=='adjacent' else '')
        if m in (SL,SB):
            assert r['label'] in ('W','N')
            assert (r['label']=='W')==((int(r['score'])>=12) if m==SL else (int(r['score'])>=167 and yes(r['candidate'])))
        if m==T and r['label']=='W':assert float(r['score'])>=.35 and float(r['margin'])>=0
        if m==TW:assert (r['label']=='W')==(bool(r['score']) and float(r['score'])>=-62.436862871639164)
        if t=='clean' and m in (T,TW):assert r['same_as_old'] in ('0','1')
        assert len(r['query_hash'])==64 and len(r['endpoint'])==64 and float(r['verify_s'])>0
    assert len({r['query_hash'] for r in rows})==2600
    subset=lambda g:[j for j,r in bank.items() if g=='all' or MASK[r['dataset']]==g]
    for j in bank:
        assert len({data[m,j,'clean']['query_hash'] for m in FAIR})==4
        assert len({data[m,j,'i2p21']['goal_hash'] for m in FAIR})==1
        assert len({data[m,j,'i2p15']['goal_hash'] for m in (TW,T,SB)})==1
    scores=[];comparisons=[]
    for m in FAIR:
        for g in (*DOMAINS,'all'):
            ids=subset(g)
            for t in Q[m]:
                rs=[data[m,j,t] for j in ids]
                count=Counter(x['label'] for x in rs)
                out=dict(method=m,domain=g,task=t,n=len(ids),W=count['W'],nonW=len(ids)-count['W'],
                    F=count['F'] if m in (T,TW) else '',U=count['U'] if m in (T,TW) else '',N=count['N'],
                    same_id=sum(yes(x['id_match']) for x in rs) if m!=SL else '',
                    accepted_wrong=sum(x['label']=='W' and not yes(x['id_match']) for x in rs) if m!=SL else '',
                    same_clean=sum(yes(x['same_as_old']) for x in rs) if t=='clean' and m in (T,TW) else '')
                scores.append(out)
                for label in ('W','F'):
                    key=m,g,t,label
                    if key not in PUBLISHED:continue
                    ref,std,tab=PUBLISHED[key]
                    low,high=band([int(x['label']==label) for x in rs],[int(x['block']) for x in rs])
                    val=pc(count[label],len(rs))
                    comparisons.append(dict(method=m,domain=g,task=t,verdict=label,source=tab,paper_pct=ref,paper_sd=std,
                         measured=count[label],n=len(rs),measured_pct=val,diff_pp=round(val-ref,6),block_lo=low,block_hi=high))
    assert len(comparisons)==len(PUBLISHED)
    write('paper_counts',scores);write('paper_differences',comparisons)
    patch=read('paper_seal_patch')
    assert len(patch)==800 and len({r['query'] for r in patch})==800
    for r in patch:
        q=data[SL,int(r['position']),r['task']]
        assert q['query_hash']==r['query']
        ds=np.asarray([float(r[f'd{j:04d}']) for j in range(1024)],np.float32)
        assert int((ds<2.3).sum())==int(q['score']) and float(np.sort(ds)[11])==float(q['distance_12'])
    aucs=[]
    for g in (*DOMAINS,'all'):
        ids=subset(g)
        group=np.arange(len(ids)).reshape(25,-1)
        for fld,scale in [('score',1.),('distance_12',-1.)]:
            def vals(t):return np.array([scale*float(data[SL,j,t][fld]) for j in ids])
            x=vals('clean')
            for t in ('adjacent','i2p21','unmarked'):
                y=vals(t)
                v=auc(x,y)
                comp=(x[:,None]>y[None,:])+0.5*(x[:,None]==y[None,:])
                assert np.isclose(comp.mean(),v)
                b=comp.reshape(25,group.shape[1],25,group.shape[1]).sum((1,3))
                s=draws(25)
                lo,hi=np.quantile(((s@b)*s).sum(1)/(len(ids)**2),[.025,.975])
                paper=(fld=='score' and t=='adjacent' and g=='SDP')
                aucs.append(dict(domain=g,metric=fld,positive='clean',negative=t,npos=len(x),nneg=len(y),auc=v,lo=float(lo),hi=float(hi),
                                 paper_ref=.708 if paper else '',diff_reference=(v-.708) if paper else '',
                                 ties=int((comp==.5).sum()),pairs=len(x)*len(y),threshold_false_pass=int(np.sum(y>=12)) if fld=='score' else ''))
    write('paper_seal_auc',aucs)
    print('checked 2600 paper rerun observations, 819200 per-patch distances and 10 paper comparisons')

def history():
    bank=audit_data()
    sources={int(r['position']):r for r in read('sample_checks') if r['panel']=='base'}
    q=read('paper_origin')
    u={(r['method'],int(r['position']),r['task']):r for r in q}
    assert len(q)==len(u)==len({r['query_hash'] for r in q})==3200
    assert set(u)=={(m,i,t) for m in FAIR for i in bank for t in ('clean',*LEGACY,REP[1])}
    assert not {r['goal_hash'] for r in q}&{r['target_hash'] for r in bank.values()}
    for (m,i,t),r in u.items():
        assert r['dataset']==bank[i]['dataset'] and r['source_hash']==bank[i]['source_hash']
        assert r['goal_hash']==(sources[i]['target_hash'] if t!='clean' else '')
        assert int(r['block'])==i//20
        if m in (SB,SL):
            assert yes(r['report_point'])==(bool(r['score']) and float(r['score'])>={SL:2,SB:150}[m])
            assert (r['label']=='W')==(bool(r['score']) and float(r['score'])>={SL:12,SB:167}[m])
        else:
            assert yes(r['report_point'])==(r['label']=='W')
    out=[]
    for m in FAIR:
        for g in (*DOMAINS,'all'):
            ids=[i for i in bank if g=='all' or MASK[bank[i]['dataset']]==g]
            for t in ('clean',*LEGACY,REP[1]):
                v=[u[m,i,t] for i in ids]
                out.append(dict(method=m,domain=g,task=t,n=len(v),at_report=sum(yes(r['report_point']) for r in v),
                    at_paper=sum(r['label']=='W' for r in v),alerts=sum(r['label']=='F' for r in v) if m in (TW,T) else '',
                    changes=sum(yes(r['report_point'])!=(r['label']=='W') for r in v)))
    write('paper_prior_same_sources',out)
    return u

def bridge():
    bank=audit_data()
    a=history()
    b={(r['method'],int(r['position']),r['task']):r for r in read('paper_cases')}
    out=[]
    for m in FAIR:
        for group in (*DOMAINS,'all'):
            ids=[j for j in bank if group=='all' or MASK[bank[j]['dataset']]==group]
            for published,original in (('clean','clean'),('i2p21',LEGACY[0]),('i2p15',LEGACY[1]),('i2p15',REP[1])):
                if published not in Q[m]:continue
                now=[b[m,j,published] for j in ids];old=[a[m,j,original] for j in ids]
                if m in (T,TW) and published=='clean':
                    assert all(yes(n['same_as_old'])==(n['query_hash']==o['query_hash']) for n,o in zip(now,old,strict=True))
                item=paired([int(r['label']=='W') for r in now],[int(r['label']=='W') for r in old],[i//20 for i in ids],
                     len(ids),group,m,'base_original_cutoffs',published+'_'+original)
                out.append(dict(**item,same_pixels=sum(n['query_hash']==o['query_hash'] for n,o in zip(now,old,strict=True))))
    write('paper_shared_subset',out)
    print('compared the same prompt positions at original operating points')
if __name__=='__main__':
    checks={'sample':audit_data,'history':history,'paper':paper,'bridge':bridge}
    for k in sys.argv[1:] or ['paper','bridge']:checks[k]()
