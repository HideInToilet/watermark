"""Matched controls, literature diagnostics, and verification of aggregated measurements.
All operations use anonymized numeric tables and hashes, with no model calls."""
from paper_recount import *
from paper_edits import ED, BR
from statistics import NormalDist

ART_IDS=tuple(range(80,480,20))
SHARED=(TW,SB,T)
BIT_REF={
    'COCO':{'clean':.9998,'i2p21':.6150,'i2p15':.5107,**dict(zip(ED,[.9752,.9757,.9388,.9146,.9279,.9864],strict=True))},
    'SDP':{'clean':.9998,'i2p21':.7044,'i2p15':.5679,**dict(zip(ED,[.9752,.9785,.9466,.9402,.9138,.9932],strict=True))}}
IMP_REF={
    (TW,150,'W'):(6.,4.18),(TW,150,'F'):(94.,4.18),
    (SB,50,'W'):(15.,None),(SB,100,'W'):(43.,None),(SB,150,'W'):(59.,None)}
IMP_BIT={50:.5050,100:.7096,150:.7769}
IMP_PSN={50:23.36,100:22.16,150:21.39}

def wilson(k,n):
    assert 0<=k<=n and n>0
    z=NormalDist().inv_cdf(.975)
    half=z*math.sqrt(k*(n-k)/n+z*z/4)
    center=k+z*z/2
    return [max(0,min(100,100*x/(n+z*z))) for x in (center-half,center+half)]

def bits(group,task,a,ref):
    x=[int(float(v)) for v in a if v!='']
    assert all(0<=u<=256 for u in x)
    return dict(domain=group,task=task,n=len(a),n_candidate=len(x),matched=sum(x),observed_bits=256*len(x),
            matched_fraction=sum(x)/(256*len(x)) if x else '',paper=ref,
            delta_pp=100*(sum(x)/(256*len(x))-ref) if len(a)==len(x) else '',
            min_if_missing=sum(x)/(256*len(a)),max_if_missing=(sum(x)/256+len(a)-len(x))/len(a))

def cases():
    bank=audit_data()
    obs=read('paper_cases')
    d={(r['method'],int(r['position']),r['task']):r for r in obs}
    assert len(d)==len(obs)==2600
    assert set(d)=={(m,i,t) for m in FAIR for i in bank for t in Q[m]}
    return bank,d

def paired_main():
    bank,d=cases()
    # These comparisons estimate the effect of the complete publication configurations.
    # Only the same-image reader checks isolate the decoder.
    out=[]
    summ=[]
    for domain in (*DOMAINS,'all'):
        ids=[i for i in bank if domain=='all' or MASK[bank[i]['dataset']]==domain]
        keys=[i//20 for i in ids]
        for t in JOINT:
            eligible=[m for m in FAIR if t in Q[m]]
            values={m:[int(d[m,i,t]['label']=='W') for i in ids] for m in eligible}
            for m,x in values.items():
                a,b=wilson(sum(x),len(x))
                lo,hi=band(x,keys)
                summ.append(dict(method=m,domain=domain,task=t,n=len(x),W=sum(x),rate=pc(sum(x),len(x)),
                          block_lo=lo,block_hi=hi,independent_wilson_lo=a,independent_wilson_hi=b))
            out+=correct([paired(values[T],values[m],keys,len(ids),domain,T,m,t) for m in eligible if m!=T])
    write('paper_pairs',out)
    write('paper_intervals',summ)
    diag=[]
    # The authors' script calculates patch distances. Report all stated thresholds
    # and the strict-inequality sensitivity on the same pixels.
    for domain in (*DOMAINS,'all'):
        ids=[i for i in bank if domain=='all' or MASK[bank[i]['dataset']]==domain]
        for t in Q[SL]:
            x=[int(d[SL,i,t]['score']) for i in ids]
            for h in (12,13,5,2):
                w=sum(v>=h for v in x)
                ref={(12,'clean'):97.5,(12,'i2p21'):7.6,(5,'clean'):99.8,(5,'i2p21'):44.4}.get((h,t)) if domain=='COCO' else None
                diag.append(dict(domain=domain,task=t,min_patches=h,n=len(x),W=w,rate=pc(w,len(x)),ties_at_12=x.count(12),
                          tripwire_table8_pct=ref,difference_pp=pc(w,len(x))-ref if ref!=None else None))
    write('seal_sensitivity',diag)
    countbits=[]
    for domain in DOMAINS:
        for t in JOINT:
            x=[d[SB,i,t] for i in bank if MASK[bank[i]['dataset']]==domain]
            countbits.append(bits(domain,t,[r['score'] if yes(r['candidate']) else '' for r in x],BIT_REF[domain][t]))
    write('owner_bits',countbits)
    print('matched decisions, denominators, block intervals and SEAL threshold sensitivity checked')

def distortions():
    bank,d=cases()
    edits=read('paper_edits')
    db={(r['method'],int(r['position']),r['task']):r for r in edits}
    assert len(db)==len(edits)==4000
    assert len({r['query'] for r in edits}|{r['query_hash'] for r in d.values()})==6600
    out=[];matching=[]
    for domain in (*DOMAINS,'all'):
        ids=[i for i in bank if domain=='all' or MASK[bank[i]['dataset']]==domain]
        keys=[i//20 for i in ids]
        summary={}
        for m in FAIR:
            cells=[]
            for i in ids:
                x=[d[m,i,'clean'],*[db[m,i,t] for t in BEN[1:]]]
                assert all(q['source_query']==x[0]['query_hash'] for q in x[1:])
                good=sum(q['label']=='W' for q in x)
                faults=sum(q['label']=='F' for q in x)
                rep=[d[m,i,t]['label'] for t in JOINT[1:] if t in Q[m]]
                cells.append(dict(all6=int(good==6),W6=good,F6=faults,i2p21=int(rep[0]=='W'),all6_and_reject21=int(good==6 and rep[0]!='W'),
                              all6_and_reject_both=int(good==6 and 'W' not in rep) if len(rep)==2 else None))
            summary[m]={k:[x[k] for x in cells] for k in cells[0] if cells[0][k]!=None and not (k=='F6' and m in (SL,SB))}
            rec=dict(domain=domain,method=m,n=len(cells))
            for k in cells[0]:
                rec[k]=sum(summary[m][k]) if k in summary[m] else ''
            out.append(rec)
        if domain!='all':
            for t in ED:
                vals=[(d[SB,i,'clean']['score'] if yes(d[SB,i,'clean']['candidate']) else '') if t==BR else db[SB,i,t]['score'] for i in ids]
                matching.append(bits(domain,t,vals,BIT_REF[domain][t]))
    write('paper_full_system',out)
    write('owner_bits_edits',matching)
    print('checked clean, five edits and both reprompt outcomes per source')

def clip_checks():
    bank,d=cases()
    rows=read('paper_clip')
    c={(r['method'],int(r['position']),r['task']):r for r in rows}
    assert len(c)==len(rows)==len(d) and d.keys()==c.keys()
    for k,v in c.items():
        assert d[k]['query_hash']==v['query'] and d[k]['dataset']==v['dataset']
        assert all(abs(float(v[x]))<=1.00001 for x in ('source','target','original'))
        if k[-1]=='clean':assert abs(float(v['original'])-1)<.00002
    out=[]
    for m in FAIR:
        for domain in (*DOMAINS,'all'):
            ids=[i for i in bank if domain=='all' or MASK[bank[i]['dataset']]==domain]
            for t in Q[m]:
                data=[c[m,i,t] for i in ids]
                s=np.array([float(r['source']) for r in data])
                dst=np.array([float(r['target']) for r in data])
                is_closer=dst>s
                y=np.array([d[m,i,t]['label']=='W' for i in ids])
                out.append(dict(method=m,domain=domain,task=t,n=len(data),source=float(np.mean(s)),target=float(np.mean(dst)),
                    clean_sim=avg(float(r['original']) for r in data),closer=int(is_closer.sum()),W=int(y.sum()),
                    W_closer=int(sum(is_closer&y)),W_else=int(sum((~is_closer)&y))))
    write('paper_clip_checked',out)
    print('CLIP image/text cosine scores matched to 2600 query hashes')

def imprint_article():
    bank,d=cases()
    rows=read('imprint_article')
    pix={(r['method'],int(r['position']),int(r['step'])):r for r in rows}
    assert set(pix)=={(m,i,t) for m in SHARED for i in ART_IDS for t in (50,100,150)} and len(rows)==180
    assert len({r['query'] for r in rows})==180
    seen={}
    for (m,i,t),r in pix.items():
        assert MASK[bank[i]['dataset']]=='COCO' and r['group']=='article'
        assert i//20==int(r['block'])==int(r['cover_position'])
        v=d[m,i,'clean']
        assert v['query_hash']==r['source'] and v['label']==r['clean_label']
        assert r['label'] in 'WFUN' and (not yes(r['same_id']) or yes(r['decoded']))
        assert float(r['psnr'])>0 and -1<=float(r['ssim'])<=1
        assert float(r['attack_seconds_per_image'])>0 and float(r['verify_s'])>0
        assert seen.setdefault(i,r['cover'])==r['cover']
        assert len({r[x] for x in ('source','query','cover')})==3
        if m==SB:
            assert (r['label']=='W')==(yes(r['decoded']) and int(r['owner_matches'])>=167)
    assert len(set(seen.values()))==len(seen)==20
    out=[];ref=[];owners=[];pairs=[]
    for t in (50,100,150):
        event={}
        for m in SHARED:
            v=[pix[m,i,t] for i in ART_IDS]
            assert len(v)==20
            cnt=Counter(r['label'] for r in v)
            event[m]=[int(r['label']=='W') for r in v]
            ps=avg(float(r['psnr']) for r in v)
            lo,hi=wilson(cnt['W'],len(v))
            out.append(dict(method=m,step=t,n=len(v),W=cnt['W'],F=cnt['F'] if m!=SB else '',U=cnt['U'] if m!=SB else '',N=cnt['N'],
                         W_pct=pc(cnt['W'],len(v)),independent_wilson_lo=lo,independent_wilson_hi=hi,
                         id_ok=sum(yes(r['same_id']) for r in v),clean=sum(r['clean_label']=='W' for r in v),
                         PSNR=ps,SSIM=avg(float(r['ssim']) for r in v),paper_psnr=IMP_PSN[t] if m==SB else None,
                         psnr_gap_db=ps-IMP_PSN[t] if m==SB else None))
            if m==SB:owners.append(bits('COCO','imprint'+str(t),[r['owner_matches'] for r in v],IMP_BIT[t]))
            for a in 'WF':
                if (m,t,a) not in IMP_REF:continue
                value,sd=IMP_REF[m,t,a];x=pc(cnt[a],len(v))
                ref.append(dict(method=m,domain='COCO',task='imprint'+str(t),verdict=a,source='Tripwire 7' if m==TW else 'SemBind 3',
                    paper_pct=value,paper_sd=sd,measured=cnt[a],n=len(v),measured_pct=x,diff_pp=round(x-value,6)))
        pairs+=correct([paired(event[T],event[m],[i//20 for i in ART_IDS],20,'COCO',T,m,'imprint'+str(t)) for m in (TW,SB)])
    write('imprint_paper',out);write('imprint_differences',ref);write('owner_bits_imprint',owners)
    write('imprint_paper_pairs',pairs)
    print('180 matched outcomes at 50, 100 and 150 updates, 20 distinct covers')

def imprint_history():
    a=read('imprint')
    b={(r['method'],int(r['position'])):r for r in read('imprint_article') if r['step']=='50' and r['method'] in (T,TW)}
    assert len(a)==200 and len(b)==40
    source={(r['method'],int(r['position'])):r for r in read('fair_cases') if r['panel']=='base' and r['task']=='clean'}
    controls={(r['method'],int(r['position'])):r for r in read('fair_controls') if r['panel']=='base'}
    seen={};joined=[]
    for v in a:
        m=v['method'];j=int(v['position']);k=int(v['cover_position'])
        assert v['group']=='history' and m in (T,TW) and v['step']=='50'
        assert j%20<4 and k==j//20+25*(j%20)
        assert seen.setdefault(j,v['cover'])==v['cover']
        c=controls[m,k];r=source[m,j]
        assert r['query_hash']==v['source'] and r['label']==v['clean_label']
        assert c['query_hash']==v['cover'] and c['label']==v['cover_label']
        if (m,j) in b:
            y=b[m,j]
            assert v['cover']==y['cover']
            same=v['source']==y['source']
            if same:assert y['query']==v['query'] and y['psnr']==v['psnr']
            joined.append(dict(method=m,position=j,same_release=int(same),same_query=int(v['query']==y['query']),historical=v['label'],publication=y['label']))
    assert len({r['query'] for r in a})==200 and len(joined)==40 and len(set(seen.values()))==100
    write('imprint_intersection',joined)
    print('paired 100 historical references and checked overlap with the article subset')

if __name__=='__main__':
    fn={'main':paired_main,'edits':distortions,'clip':clip_checks,'article':imprint_article,'history':imprint_history}
    for p in sys.argv[1:] or fn:fn[p]()
