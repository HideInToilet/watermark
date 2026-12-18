"""Six published distortion rates for GS++-S. The factor-one brightness row repeats the clean query."""
from paper_recount import *
from collections import Counter
BR='brightness1'
ED=('jpeg70',BR,'blur3','noise001','median7','resize05')
REF={'COCO':[96,96,92,84,89,98],'SDP':[96,96,94,89,85,99]}
MEANS={'COCO':92.5,'SDP':93.2}
def check():
    a=audit_data()
    c={(r['method'],int(r['position'])):r for r in read('paper_cases') if r['task']=='clean'}
    rows=read('paper_edits')
    b={(r['method'],int(r['position']),r['task']):r for r in rows}
    assert len(c)==800 and len(rows)==len(b)==4000
    for (m,i,t),r in b.items():
        assert (r['dataset'],r['block'])==(a[i]['dataset'],a[i]['block'])
        assert c[m,i]['query_hash']==r['source_query']!=r['query']
        assert t in BEN[1:] and r['label'] in ('W','F','U','N')
        if m==SL:assert (r['label']=='W')==(int(float(r['score']))>=12)
        if m==SB:assert (r['label']=='W')==(bool(r['score']) and float(r['score'])>=167)
        if m==T and r['label']=='W':assert float(r['score'])>=.35
        if m==TW:assert (r['label']=='W')==(bool(r['score']) and float(r['score'])>=-62.436862871639164)
    out=[];detail=[]
    for g in (*DOMAINS,'all'):
        ids=[i for i,v in a.items() if g=='all' or MASK[v['dataset']]==g]
        for m in FAIR:
            def which(i,t):return c[m,i] if t in ('clean',BR) else b[m,i,t]
            y={}
            for t in ['clean',*ED]:
                q=[which(i,t)['label'] for i in ids]
                f=Counter(q)
                y[t]=f['W']
                ref=REF[g][ED.index(t)] if m==SB and g!='all' and t in ED else None
                val=pc(f['W'],len(ids))
                detail.append(dict(method=m,domain=g,task=t,n=len(ids),W=f['W'],F=f['F'] if m in (TW,T) else '',
                           U=f['U'] if m in (TW,T) else '',N=f['N'],measured_pct=val,paper_pct=ref,diff_pp=val-ref if ref is not None else None))
            sum5=sum(y[t] for t in BEN[1:])
            sum6=sum5+y[BR]
            ref=MEANS[g] if m==SB and g!='all' else None
            mean6=pc(sum6,6*len(ids))
            out.append(dict(method=m,domain=g,n=len(ids),**y,edits5=sum5,mean5=pc(sum5,5*len(ids)),edits6=sum6,mean6=mean6,
                      reported_mean6=ref,diff_mean6=round(mean6-ref,6) if ref is not None else '',
                      all_normal=sum(all(which(i,t)['label']=='W' for t in BEN) for i in ids)))
    write('paper_edits_total',out);write('paper_edits_detail',detail)
    print('verified five independent edits on each of 800 releases; brightness x 1 is the same query')
if __name__=='__main__':check()
