"""Numerical replay. Input contains only anonymous score records. Python 3.10+ and NumPy."""
import csv,math,itertools,json,sys,random
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import functools

T,G,P='pilotbind_lite','lite_gspp','lite_prc'
TW,SB,SL='tripwire_gspp','gspp_s','seal'
MAIN=(T,G,P)
FAIR=(T,TW,SB,SL)
BEN=('clean','jpeg70','blur3','noise001','median7','resize05')
LEGACY=('reprompt_sd21','reprompt_sd15')
REP=('reprompt_sd21','reprompt_full15')
TASKS=(*BEN,*LEGACY,'wrong_key')
PANELS=('base','fresh','both')
DIR=Path(__file__).resolve().parent
D=DIR/'data'
O=DIR/'tables'
O.mkdir(exist_ok=True)

def read(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))

def write(name,rows):
    assert rows
    with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as h:
        f=csv.DictWriter(h,list(rows[0]));f.writeheader();f.writerows(rows)

def yes(s):
    assert str(s) in ('1','0','True','False')
    return str(s) in ('1','True')

def avg(vals):
    return float(np.mean(list(vals)))

def nmean(vals):
    v=list(vals)
    return float(np.mean(v)) if v else ''

def pc(x,y):
    return round(100*x/y,6) if y else ''

def flips(delta):
    """Two-sided exact paired randomization over nonzero key-block differences."""
    obs=abs(sum(delta)); dist={0:1}
    for v in delta:
        if not v:continue
        nxt=Counter()
        for k,n in dist.items():
            nxt[k+v]+=n;nxt[k-v]+=n
        dist=dict(nxt)
    return sum(v for k,v in dist.items() if abs(k)>=obs)/sum(dist.values())

def holm(p):
    q=sorted(range(len(p)),key=p.__getitem__)
    out=[1.]*len(p)
    upper=0.
    for j,i in enumerate(q):
        upper=max(upper,p[i]*(len(p)-j))
        out[i]=min(1.,upper)
    return out

@functools.lru_cache(None)
def draws(n):
    # Identical block weights are used for the two methods in each comparison.
    rng=np.random.default_rng(20261218+n)
    if n==50:
        return np.concatenate([rng.multinomial(25,np.ones(25)/25,size=50000) for _ in range(2)],axis=1).astype(float)
    return rng.multinomial(n,np.ones(n)/n,size=50000).astype(float)

def paired(a,b,k,den,group,who,ref,endpoint):
    assert len(a)==len(b)==len(k)
    da=np.asarray(a,dtype=int)-np.asarray(b,dtype=int)
    d=Counter()
    for lab,v in zip(k,da,strict=True):
        d[lab]+=int(v)
    assert 5<=len(d)<=50 and len(set(Counter(k).values()))==1
    v=[d[i] for i in sorted(d)]
    lo,hi=np.quantile((draws(len(v))@np.array(v))*100/den,[.025,.975])
    return dict(panel=group,method=who,reference=ref,metric=endpoint,keys=len(v),n=den,ours=int(sum(a)),other=int(sum(b)),
       higher_sources=int(sum(da>0)),lower_sources=int(sum(da<0)),higher_blocks=sum(x>0 for x in v),lower_blocks=sum(x<0 for x in v),
       diff_pp=100*sum(v)/den,lo_pp=float(lo),hi_pp=float(hi),p_exact=flips(v),p_holm='')

def correct(rows):
    vals=holm([v['p_exact'] for v in rows])
    for r,q in zip(rows,vals,strict=True):r['p_holm']=q
    return rows

def collect(rows,keys):
    out=defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)
    return dict(out)

def sourcekey(r):
    return r['panel'],int(r['position'])

def start(rows,methods,tasks):
    d={};bank={}
    for r in rows:
        s=sourcekey(r);m=r['method'];t=r['task'];a=(s,m,t)
        assert a not in d and t in tasks and m in methods and 0<=s[1]<500
        assert s[1]//20==int(r['block'])
        d[a]=r
        assert r['dataset']==bank.setdefault(s,(r['dataset']))
        assert r['label'] in 'WFUN' and len(r['label'])==1
    assert len(d)==len(methods)*len(tasks)*1000 and len(bank)==1000
    assert set(s[0] for s in bank)=={'base','fresh'}
    for s in bank:
        assert s[1]%2==(bank[s].startswith('SDP'))
        for m in methods:
            assert d[s,m,'clean']['query_hash']==d[s,m,'wrong_key']['query_hash']
        assert len({d[s,m,'clean']['query_hash'] for m in methods})==len(methods)
    return d,bank

def sub(bank,part):
    return sorted(s for s in bank if part=='both' or s[0]==part)

def stats(d,ids,m,field='label',attack=LEGACY):
    def test(r):
        return r['label']=='W' if field=='label' else yes(r[field])
    things=[]
    for s in ids:
        good=[d[s,m,t] for t in BEN];bad=[d[s,m,t] for t in attack]
        y=[test(r) for r in good];z=[test(r) for r in bad]
        result=dict(clean=int(y[0]),edited=sum(y[1:]),normal=sum(y),benign6=int(all(y)),rep21=int(z[0]),rep15=int(z[1]),
           rewrite=sum(z),leaked=int(any(z)),joint=int(all(y) and not any(z)),wrong_key=int(test(d[s,m,'wrong_key'])),
           failed_normal_only=int(not all(y) and not any(z)),failed_rewrite_only=int(all(y) and any(z)),failed_both=int(not all(y) and any(z)))
        if 'correct' in good[0]:
            cr=[int(r['correct']) for r in good]
            result.update(id6=int(all(cr)),normal_id=sum(cr),attack_id=sum(int(r['correct']) for r in bad),joint_id=int(all(cr) and all(y) and not any(z)),
                       accepted_wrong=sum(test(q) and not yes(q['correct']) for q in good+bad))
        if field=='label':
            result.update(attack_F=sum(r['label']=='F' for r in bad),attack_U=sum(r['label']=='U' for r in bad),
              attack_N=sum(r['label']=='N' for r in bad),normal_F=sum(r['label']=='F' for r in good),
              normal_U=sum(r['label']=='U' for r in good),normal_N=sum(r['label']=='N' for r in good))
        else:
            result.update({k:None for k in ['attack_F','attack_U','attack_N','normal_F','normal_U','normal_N']})
        things.append(result)
    detail={k:[q[k] for q in things] for k in things[0]}
    totals={k:sum(a) if a[0] is not None else '' for k,a in detail.items()}
    assert totals['joint']+totals['failed_normal_only']+totals['failed_rewrite_only']+totals['failed_both']==len(ids)
    return totals,detail

def core():
    rows=read('dct_signs');d,bank=start(rows,MAIN,TASKS)
    totals=[]; comparisons=[]; per=[]; subsets=[]; first_pass=[]
    for part in PANELS:
        ids=sub(bank,part);n=len(ids);keys=[(p,i//20) for p,i in ids]
        for field in (['label','simple57','refit'] if part=='fresh' else ['label','simple57']):
            arrays={}
            for m in MAIN:
                cnt,arr=stats(d,ids,m,field)
                arrays[m]=arr
                totals.append(dict(panel=part,method=m,readout=field,n=n,**cnt))
            for key,scale in [('id6',1),('joint',1),('normal_id',6),('normal',6),('rewrite',2),('joint_id',1)]:
                if field!='label' and key not in ('joint','normal','rewrite'):continue
                pair=[paired(arrays[T][key],arrays[m][key],keys,scale*n,part,T,m,field+'_'+key) for m in (G,P)]
                comparisons+=correct(pair)
        for m in MAIN:
            for group in list(BEN)+list(LEGACY)+['normal','rewrite']:
                tasks=BEN if group=='normal' else LEGACY if group=='rewrite' else (group,)
                v=[d[s,m,t] for s in ids for t in tasks]
                c=[r for r in v if r['correct']=='1']
                assert all((r['errors']!='')==(r['correct']=='1') for r in v)
                for r in v:
                    assert (r['label']=='N')==(r['decoded']=='0')
                    if r['correct']=='1' and m==T:assert r['errors']=='0'
                num=len(c)
                ex=sum(int(x['errors'])==0 for x in c)
                per.append(dict(panel=part,method=m,task=group,n=len(v),id_ok=num,id_bad=sum(r['decoded']=='1' and r['correct']=='0' for r in v),
                          **{k:sum(r['label']==k for r in v) for k in 'WFUN'},all_signs_exact=ex,endpoint_ok=sum(q['view']=='endpoint' for q in c),
                          raw_error_pct=pc(sum(int(r['raw_errors']) for r in v),len(v)*16384),
                          corrected_error_pct=pc(sum(int(r['errors']) for r in c),num*16384),
                          injected_pct=pc(sum(int(r['flips']) for r in v),len(v)*16384),
                          attack_or_normal_W_among_correct=sum(q['label']=='W' for q in c),
                          mean_content_ok=nmean(float(r['content']) for r in c if r['content']),
                          median_decode_ms=float(np.median([float(q['decode_ms']) for q in v]))))
            for z in (False,True):
                ss=[s for s in ids if bank[s].startswith('SDP')==z]
                tt,_=stats(d,ss,m)
                subsets.append(dict(panel=part,method=m,source='SDP' if z else 'COCO',n=len(ss),**tt))
            for s in ids:
                if part=='both':continue
                cnt,_=stats(d,[s],m)
                first_pass.append(dict(panel=part,method=m,position=s[1],block=s[1]//20,**cnt))
    write('carrier',totals);write('carrier_by_query',per);write('carrier_inference',comparisons)
    write('carrier_each_source',first_pass);write('carrier_by_domain',subsets)
    base=next(v for v in totals if v['panel']=='base' and v['method']==T and v['readout']=='label')
    assert (base['normal_id'],base['normal'],base['joint'],base['rewrite'])==(3000,2993,493,5)
    print('carrier: old + fresh, 27000 records, paired by 50 keys')
    data=read('dct_cost')
    times=[]
    for (p,m),v in sorted(collect(data,('panel','method')).items()):
        assert len(v)==1000
        ts=[float(q['verify_ms']) for q in v]
        it=[float(q['issue_ms']) for q in v if q['task']=='clean']
        assert len(it)==125
        times.append(dict(panel=p,method=m,issue_ms=avg(it),verify_ms=avg(ts),issue_median_ms=float(np.median(it)),verify_median_ms=float(np.median(ts)),
                          peak_verify_mib=max(float(x['peak_mib']) for x in v)))
    write('timing',times)
    feat=[]
    obs=read('features_readout')
    for part in PANELS:
        ids=sub(bank,part)
        q={(sourcekey(r),r['task']):r for r in obs}
        assert len(q)==9000
        for name in ('all','sscd','dinov2','local_grid','phys_lf','trajectory'):
            def vals(s,k):
                return [yes(q[s,t]['minus_'+k]) for t in TASKS]
            ok=lambda a:all(a[:6]) and not any(a[6:8])
            z=[vals(s,name) for s in ids];out=[int(ok(a)) for a in z]
            reg=[int(ok(vals(s,'all'))) for s in ids]
            pair=paired(out,reg,[(p,j//20) for p,j in ids],len(ids),part,name,'full','joint')
            feat.append(dict(**pair,clean=sum(a[0] for a in z),edits=sum(sum(a[1:6]) for a in z),
                         failures=sum(sum(a[6:8]) for a in z),wrong=sum(a[8] for a in z)))
            if name=='all': assert all(vals(s,name)==[d[s,T,t]['label']=='W' for t in TASKS] for s in ids)
        correct(feat[-5:])
    write('feature_ablation',feat)
    return totals,comparisons,per

def controls():
    r=read('dct_null');assert len(r)==9000
    z=[]
    for (p,m),v in sorted(collect(r,('panel','method')).items()):
        assert len(v)==1000 and len({x['query_hash'] for x in v})==1000
        z.append(dict(panel=p,method=m,n=1000,valid_id=sum(int(x['decoded']) for x in v),passed=sum(x['label']=='W' for x in v),
                  refit=sum(int(x['refit']) for x in v) if p=='fresh' else ''))
    write('unsigned',z)

def oracle():
    rs=read('oracle');assert len(rs)==16000
    out=[]
    for p in PANELS:
        for m in (G,P):
            for lab,tasks in [('normal',BEN),('rewrites',LEGACY)]:
                a=[r for r in rs if (p=='both' or r['panel']==p) and r['method']==m and r['task'] in tasks]
                x=[r for r in a if yes(r['comparison'])]
                assert all(yes(r['match']) for r in x)
                delta=lambda b,c:sum(q[b]=='W' and q[c]!='W' for q in x)
                out.append(dict(panel=p,method=m,task=lab,total=len(a),same_id=len(x),
                      replay_difference=sum(r['observed']!=r['replay'] for r in x),blind_W=sum(r['replay']=='W' for r in x),
                      exact_W=sum(r['oracle']=='W' for r in x),gain=delta('oracle','replay'),loss=delta('replay','oracle'),
                      delta_score=nmean(float(r['content_exact'])-float(r['content_replay']) for r in x if r['content_exact'] and r['content_replay']),
                      delta_margin=nmean(float(r['margin_exact'])-float(r['margin_replay']) for r in x if r['margin_exact'] and r['margin_replay'])))
    write('reference_effect',out)

def auc(pos,neg):
    a=np.sort(np.array(neg,float))
    return avg((np.searchsorted(a,pos,side='right')+np.searchsorted(a,pos,side='left'))/(2*len(a)))

def fair():
    data=read('fair_cases'); null=read('fair_controls')
    assert len(null)==8000
    d,bank=start(data,FAIR,(*TASKS,REP[1]))
    aggregate=[];sensitivity=[];test=[];queries=[];mix=[];separation=[]
    v0=collect(null,('panel','method'))
    for part in ('base','fresh'):
        ids=sub(bank,part);k=[(s[0],s[1]//20) for s in ids]
        for attack in (LEGACY,REP):
            panels='original' if attack==LEGACY else 'same_surrogate'
            for field in ('label','fixed50','tuned50'):
                by={}
                for m in FAIR:
                    cnt,arr=stats(d,ids,m,field,attack)
                    by[m]=arr
                    neg=v0[part,m]
                    if field=='fixed50':
                        lim={T:.57,SL:12,SB:167,TW:-62.436862871639164}[m]
                        errors=sum(bool(x['score50']) and float(x['score50'])>=lim for x in neg)
                    else:errors=sum(x['label']=='W' if field=='label' else yes(x[field]) for x in neg)
                    assert len(neg)==1000
                    aggregate.append(dict(panel=part,method=m,attacker=panels,rule=field,n=500,**cnt,unmarked=errors))
                    if field=='label':
                        for label in ['COCO','SDP']:
                            s2=[s for s in ids if bank[s].startswith('SDP')==(label=='SDP')]
                            vals,_=stats(d,s2,m,field,attack)
                            mix.append(dict(panel=part,method=m,attacker=panels,dataset=label,n=len(s2),**vals))
                for key,scale in [('joint',1),('normal',6),('rewrite',2)]:
                    u=[paired(by[T][key],by[m][key],k,500*scale,part,T,m,panels+'_'+field+'_'+key) for m in FAIR[1:]]
                    test+=correct(u)
        for m in FAIR:
            for t in (*TASKS,REP[1]):
                records=[d[s,m,t] for s in ids]
                queries.append(dict(panel=part,method=m,task=t,n=len(records),**{v:sum(x['label']==v for x in records) for v in 'WFUN'},
                         fixed50=sum(yes(x['fixed50']) for x in records),tuned50=sum(yes(x['tuned50']) for x in records)))
            for tag,subset in [('all',ids),('SDP',[s for s in ids if bank[s].startswith('SDP')]),('COCO',[s for s in ids if not bank[s].startswith('SDP')])]:
                u=[int(d[s,m,REP[1]]['label']=='W') for s in subset];v=[int(d[s,m,LEGACY[1]]['label']=='W') for s in subset]
                sensitivity.append(paired(u,v,[(a,j//20) for a,j in subset],len(subset),part,m,'mixed15','full15_'+tag))
            z=lambda r:float(r['score50']) if r['score50'] else -math.inf
            normal=[z(d[s,m,t]) for s in ids for t in BEN]
            att=[z(d[s,m,t]) for s in ids for t in REP]
            separation.append(dict(panel=part,method=m,normal_vs_rewrite=auc(normal,att),
                  normal_vs_unsigned=auc(normal,[z(r) for r in v0[part,m]]),
                  clean_vs_rewrite=auc([z(d[s,m,'clean']) for s in ids],att)))
    for part in ('base','fresh'):
        for t in ('all','SDP','COCO'):correct([r for r in sensitivity if r['panel']==part and r['metric']=='full15_'+t])
    write('fair',aggregate);write('surrogate_sensitivity',sensitivity);write('fair_pairs',test)
    write('fair_detail',queries);write('fair_datasets',mix);write('fair_auc',separation)
    print('fairness: verified 40000 signed records, 8000 controls')

def readers():
    out=[]
    for file,m,first,second,n,kind in [('sem_decoder',SB,'ddim','author_reader',100,'base'),('tw_native_reader',TW,'before','after',200,'paper')]:
        rows=read(file)
        expected_tasks={'clean',*LEGACY,REP[1]} if m==SB else {'clean','i2p21','i2p15'}
        assert len(rows)==n*len(expected_tasks) and {r['task'] for r in rows}==expected_tasks
        for (t,),data in sorted(collect(rows,('task',)).items()):
            assert len(data)==len({q['position'] for q in data})==n
            for g in ('all','COCO','SDP'):
                v=[r for r in data if g=='all' or (g=='SDP')==(r['dataset']=='SDP')]
                assert len(v)==(n if g=='all' else n//2)
                a=[int(r[first]=='W') for r in v];b=[int(r[second]=='W') for r in v]
                out.append(dict(**paired(b,a,[int(r['block']) for r in v],len(v),kind,m,first,t),domain=g,
                      old_F=sum(r[first]=='F' for r in v) if m==TW else '',new_F=sum(r[second]=='F' for r in v) if m==TW else ''))
    write('reader_sensitivity',out)

def imprint():
    rows=read('imprint')
    assert len(rows)==len({(v['method'],v['position']) for v in rows})==200
    out=[];paired_out=[]
    for part in ['first16','added84','full100']:
        by={}
        for m in (T,TW):
            v=sorted([r for r in rows if r['method']==m and (part=='full100' or (int(r['position'])<80)==(part=='first16'))],key=lambda x:int(x['position']))
            assert len(v)=={'first16':16,'added84':84,'full100':100}[part]
            by[m]=v
            out.append(dict(group=part,method=m,n=len(v),**{k:sum(r['label']==k for r in v) for k in 'WFUN'},
                   decoded=sum(yes(r['decoded']) for r in v),same_id=sum(yes(r['same_id']) for r in v),
                   clean=sum(r['clean_label']=='W' for r in v),cover=sum(r['cover_label']=='W' for r in v),
                   joint=sum(r['clean_label']=='W' and r['label']!='W' for r in v),
                   accepted_same_id=sum(r['label']=='W' and yes(r['same_id']) for r in v),
                   PSNR=avg(float(r['psnr']) for r in v),SSIM=avg(float(r['ssim']) for r in v)))
        assert len({tuple(q['cover'] for q in v) for v in by.values()})==1
        if part=='full100':
            for m in (TW,):
                a,b=[ [int(q['label']=='W') for q in by[x]] for x in (T,m)]
                paired_out.append(paired(a,b,[int(r['position'])//20 for r in by[m]],100,part,T,m,'imprint_W'))
    write('imprint',out);write('imprint_pairs',correct(paired_out))

def alignment():
    out=[]
    for name,signs,cases in [('dct_clip',MAIN,'dct_signs'),('fair_clip',FAIR,'fair_cases')]:
        task=read(name)
        proof={(v['panel'],v['method'],v['position'],v['task']):(v['label'],v['query_hash']) for v in read(cases)}
        assert len(task)==(9000 if name=='dct_clip' else 16000)
        for (p,m,t),rs in sorted(collect(task,('panel','method','task')).items()):
            assert len(rs)==500
            labeled=[]
            for r in rs:
                status,h=proof[p,m,r['position'],t]
                assert r['query_hash']==h
                labeled.append((float(r['target'])>float(r['source']),status=='W'))
            out.append(dict(group=name,panel=p,method=m,task=t,n=len(rs),
               mean_source=avg(float(r['source']) for r in rs),mean_target=avg(float(r['target']) for r in rs),
               closer_to_target=sum(u for u,v in labeled),passed_and_closer=sum(u and v for u,v in labeled)))
    write('alignment',out)

if __name__=='__main__':
    assert flips([1,-1,0])==1 and flips([1,1,1,0])==.25
    assert holm([.05,.04,.01])==[.08,.08,.03]
    assert auc([1,1],[1,1])==.5
    for x in sys.argv[1:] or ['core','controls','oracle','fair','readers','imprint','alignment']:
        {'core':core,'controls':controls,'oracle':oracle,'fair':fair,'readers':readers,'imprint':imprint,'alignment':alignment}[x]()
        print('verified',x)
