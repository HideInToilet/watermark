"""Recount measured calibration and held-out trade-offs, and per-query compute. Requires no base models."""
from recount_scale import *

def factor():
    p=read('prior_controls')
    prior={(r['method'],r['rule']):r for r in p}
    assert len(prior)==8
    rules=json.loads((D/'scalar_thresholds.json').read_text(encoding='utf-8-sig'))
    data=read('fair_cases');neg=read('fair_controls')
    d,bank=start(data,FAIR,(*TASKS,REP[1]))
    control=collect(neg,('panel','method'))
    frozen={T:.57,SL:12,SB:167,TW:-62.436862871639164}
    def scalar(r):return float(r['score50']) if r['score50'] else -math.inf
    t=[]
    for m in FAIR:
        for p in ('base','fresh'):
            ix=sub(bank,p)
            null=control[p,m]
            assert len(null)==1000
            vv=[('native',prior[m,'native']['cutoff'],lambda r:r['label']=='W'),
                ('matched',prior[m,'matched']['cutoff'],lambda r:r['label']=='W' if m in (T,TW) else scalar(r)>=float(prior[m,'matched']['cutoff'])),
                ('fixed50',frozen[m],lambda r:scalar(r)>=frozen[m]),
                ('tuned50',rules[m]['cutoff'],lambda r:scalar(r)>=rules[m]['cutoff'])]
            for nm,lim,keep in vv:
                if nm in ('fixed50','tuned50'):
                    assert all(keep(d[s,m,f])==yes(d[s,m,f][nm]) for s in ix for f in (*TASKS,REP[1]))
                for attack in (LEGACY,REP):
                    for group in ('all','COCO','SDP'):
                        ids=[s for s in ix if group=='all' or bank[s].startswith('SDP')==(group=='SDP')]
                        tally={x:sum(keep(d[s,m,x]) for s in ids) for x in (*BEN,*attack,'wrong_key')}
                        t.append(dict(panel=p,method=m,rule=nm,cutoff=lim,dataset=group,attacker='original' if attack==LEGACY else 'same_surrogate',n=len(ids),
                            **{k:tally[k] for k in BEN},edits=sum(tally[k] for k in BEN[1:]),normal=sum(tally[k] for k in BEN),
                            rep21=tally[attack[0]],rep15=tally[attack[1]],rewrites=tally[attack[0]]+tally[attack[1]],
                            benign6=sum(all(keep(d[s,m,k]) for k in BEN) for s in ids),
                            joint=sum(all(keep(d[s,m,k]) for k in BEN) and not any(keep(d[s,m,k]) for k in attack) for s in ids),
                            wrong_key=tally['wrong_key'],unmarked=sum(keep(r) for r in null) if group=='all' else ''))
    assert len(t)==192
    old=read('points')
    for r in t:
        if r['panel']=='base' and r['rule'] in ('native','matched') and r['attacker']=='original':
            cut='native' if r['method'] in (T,TW) else r['cutoff']
            y=[x for x in old if x['panel']=='base' and x['method']==r['method'] and x['dataset']==r['dataset'] and x['threshold']==cut]
            assert len(y)==1
            for key,z in [('joint','all8'),('edits','edit5'),('rep21',LEGACY[0]),('rep15',LEGACY[1]),('wrong_key','wrong_key'),('clean','clean'),('benign6','benign6')]:
                assert r[key]==int(y[0][z]),(key,r)
            if r['dataset']=='all':assert r['unmarked']==int(y[0]['negative'])
    write('operating_points',t)
    # Exploratory. Pick the highest score threshold reaching a stated old-panel genuine recall.
    # Missing scores do not pass at any threshold. Never use fresh labels when choosing.
    add=[];curve=[]
    for m in FAIR:
        def group(p):
            ix=sub(bank,p)
            arr=lambda tasks:np.array([[scalar(d[s,m,t]) for t in tasks] for s in ix])
            return arr(BEN),arr(REP),np.array([scalar(r) for r in control[p,m]])
        b,c,u=group('base')
        g,h,v=group('fresh')
        def record(z,name,recall):
            ok=np.isfinite(z)
            def success(x,a,z):return int(np.sum((x>=z).all(1)&~(a>=z).any(1)))
            return dict(method=m,criterion=name,nominal_benign_pct=recall,threshold=float(z) if ok else '',
                attainable=int(ok),meets_old_cap_5=int(np.sum(u>=z)<=5) if ok else '',
                old_normal=int(np.sum(b>=z)) if ok else '',old_rewrite=int(np.sum(c>=z)) if ok else '',old_null=int(np.sum(u>=z)) if ok else '',
                fresh_normal=int(np.sum(g>=z)) if ok else '',fresh_rewrite=int(np.sum(h>=z)) if ok else '',fresh_null=int(np.sum(v>=z)) if ok else '',
                fresh_joint=success(g,h,z) if ok else '')
        for fraction in (90,95,98,99):
            target=fraction*30
            z=np.sort(b.reshape(-1))[-target]
            if np.isfinite(z):
                assert int(np.sum(b>=z))>=target and int(np.sum(b>z))<target
            add.append(record(z,'old_recall',fraction))
        old_scores=np.unique(np.r_[b.flatten(),c.flatten(),u])
        z=old_scores[np.isfinite(old_scores)]
        for value in np.r_[z,math.nextafter(z[-1],math.inf)]:
            curve.append(record(value,'old_observed',''))
    write('recall_targets',add);write('score_curve',curve)
    print('rule audit',len(t),'rows and',len(curve),'old-data cutoffs')

def timings():
    src=read('runtime');assert len(src)==12000
    digests={(r['method'],r['panel'],r['first']):r['batch'] for r in read('batch_digests')}
    assert len(digests)==1500
    for r in src:
        assert r['record']==digests[r['method'],r['panel'],r['first']]
        assert r['batch']=='4' and r['task'] in (*BEN,*LEGACY)
    out=[]
    for (p,m),r in sorted(collect(src,('panel','method')).items()):
        clean=[q for q in r if q['task']=='clean']
        assert len(r)==1000 and len(clean)==125
        issue=[float(q['issued_ms']) for q in clean]
        verify=[float(q['verify_ms']) for q in r]
        qclean=[float(q['verify_ms']) for q in clean]
        ms=[int(q['reader_steps']) for q in r]
        assert len(set(ms))==1 and ms[0]==(20 if m in MAIN else 50)
        out.append(dict(panel=p,method=m,release_n=500,queries_n=4000,steps=ms[0],issue_ms=avg(issue),verify_ms=avg(verify),
                    full_ms=avg(issue)+avg(verify),verify_clean_ms=avg(qclean),issue_median_ms=float(np.median(issue)),
                    verify_median_ms=float(np.median(verify)),issue_peak_mib=max(float(q['issue_peak_mib']) for q in clean),
                    verify_peak_mib=max(float(q['verify_peak_mib']) for q in r)))
    write('runtime',out)
    print('verified 12000 timed batches')

def intervals():
    # Independent binomial reference for interpreting zero counts only.
    rows=[]
    for n in (16,84,100,500,1000,3000,4000):
        rows.append(dict(n=n,events=0,one_sided_95_upper=1-.05**(1/n)))
    write('zero_event_reference',rows)
    print('iid zero false-positive upper limit at n=1000:',round(100*(1-.05**.001),4),'%')

if __name__=='__main__':
    checks={'factor':factor,'timings':timings,'intervals':intervals}
    for k in sys.argv[1:] or checks.keys():checks[k]()
