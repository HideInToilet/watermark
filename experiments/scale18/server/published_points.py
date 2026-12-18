"""Recount the same fixed responses at literature and common-panel operating points."""
import csv,os,json
from collections import Counter
from pathlib import Path
from design import *
from experiments.frontier import seal,sembind
from experiments.budget.metrics import validate_labels

def run():
    confirm()
    out,raws=[],[]
    subsets={'talk':set(range(124))|set(range(180,288))|set(range(360,428)),'base':set(range(500))}
    checks={T:['native'],TW:['native','strict'],'gspp_s':[167,150,236],'seal':[12,5,2]}
    for m,limits in checks.items():
        sig,v=protocol.arm(m)
        def read(split,tab,null):
            ans={}
            for i in range(0,len(tab),4):
                f=engine.score_file(B/split,m,i)
                b=engine.validate(load(f),m,v,tab[i:i+4],sig,null=null)
                for rec in b['scores']:
                    p,t,r=rec['position'],rec['task'],rec['raw']
                    assert (p,t) not in ans
                    ans[p,t]=r
                    raws.append(dict(method=m,split=split,position=p,task=t,dataset=tab[p]['dataset'],
                        matches=r.get('matches',''),query=rec['query'],trace=rec['trace'],detected=r.get('index_hat') is not None,
                        correct=r.get('index_hat') is not None and r.get('index_hat')==tab[p].get('issue')))
            return ans
        signed=read('test',table('base'),False)
        neg=read('negative',negative('negative'),True)
        for lim in limits:
            def passed(x):
                if m==TW and lim=='strict':
                    return tripwire.classify(m,x,{'minimum_score':tripwire.STRICT})=='W'
                if m in (TW,T):
                    return outcome(m,x)=='W'
                module=seal if m=='seal' else sembind
                if lim in (12,167):
                    assert module.classify(m,x,None)==module.classify(m,x,{'minimum_matches':lim})
                return module.classify(m,x,{'minimum_matches':lim})=='W'
            for group,idx in subsets.items():
                for d in ('all','val','SDP'):
                    sel=[i for i in sorted(idx) if d=='all' or table('base')[i]['dataset']==d]
                    a={k:sum(passed(signed[i,k]) for i in sel) for k in engine.CONDITIONS}
                    tally=Counter((all(passed(signed[i,k]) for k in BENIGN),any(passed(signed[i,t]) for t in ATTACKS)) for i in sel)
                    a.update(edit5=sum(a[t] for t in BENIGN[1:]),benign6=sum(z for (b,r),z in tally.items() if b),rewrites=sum(a[t] for t in ATTACKS),
                        unsafe_sources=sum(z for (b,r),z in tally.items() if r),all8=tally[True,False],only_normal_fail=tally[False,False],
                        only_rewrite_fail=tally[True,True],both_fail=tally[False,True],negative=sum(passed(r) for r in neg.values()))
                    out.append(dict(panel=group,method=m,threshold=lim,dataset=d,n=len(sel),**a))
                    if group=='base' and d!='SDP':
                        print(m,lim,d,len(sel),*[a[k] for k in ('clean','edit5','reprompt_sd21','reprompt_sd15','all8','wrong_key','negative')])
    for name,rows in [('points',out),('point_proof',raws)]:
        with open(S/'csv'/(name+'.csv'),'w',encoding='utf-8-sig',newline='') as h:
            w=csv.DictWriter(h,list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
    os.umask(0o077)
    run()
