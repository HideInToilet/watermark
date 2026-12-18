"""Paired historical readings on the 200 selected source positions. CPU only."""
from native_design import *
from collections import Counter

def run():
    identity()
    result=[]
    old={SB:150,SL:2}
    for m in FOUR:
        for i in BLOCKSTRIDE:
            v=release('base',m,i)
            queries=v['scores']+load_extra(REP,'base',m,i)
            assert len(queries)==40
            for q in queries:
                j,t=q['position'],q['task']
                if t not in ('clean','reprompt_sd21',OLD,REP):continue
                r=q['raw']
                label=regular(m,r)
                sc=scalar(m,r)
                if m!=T:assert (label=='W')==(sc is not None and sc>=PUBLISHED[m])
                passed=(sc is not None and sc>=old[m]) if m in old else label=='W'
                if m==SB:assert passed==(sembind.classify(m,r,dict(minimum_matches=150))=='W')
                result.append(dict(method=m,position=j,dataset=row(j)['dataset'],block=j//20,task=t,source_hash=row(j)['sha256'],
                   goal_hash=row(j)['target_sha'] if t!='clean' else '',query_hash=q['query'],trace=q['trace'],label=label,score=sc,
                   same_id=int(r['index_hat']==row(j)['issue']) if m!=SL else '',report_point=int(passed)))
        for t in ('clean','reprompt_sd21',OLD,REP):
            u=[r for r in result if r['method']==m and r['task']==t]
            assert len(u)==200
            print(m,t,len(u),sum(r['report_point'] for r in u),sum(r['label']=='W' for r in u),flush=True)
    assert len({r['query_hash'] for r in result})==len(result)==3200
    write_csv('paper_origin',result)

if __name__=='__main__':
    os.umask(0o077)
    run()
