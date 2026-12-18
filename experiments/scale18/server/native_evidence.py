"""Publish anonymized, source-ordered derived measurements and verify pixel and decision identities."""
from native_design import *
from collections import Counter

def collect_native(m,check=True):
    assert m in FOUR
    out=[];patch=[];seen=set()
    for i in BLOCKSTRIDE:
        if not score_path(m,i).exists():
            if check:raise RuntimeError(f'Incomplete {m} {i}')
            continue
        v=verify_scores(m,i)
        for r in v:
            j,t=r['position'],r['task']
            im,x=fetch(m,j,t)
            q=x['query']
            assert q==r['query_hash'] and q not in seen
            seen.add(q)
            a=assign(j)
            z=dict(method=m,position=j,dataset=a['dataset'],block=a['block'],task=t,source_hash=a['source_hash'],
                   goal_hash=a['target_hash'] if t.startswith('i2p') else a['adjacent_hash'] if t=='adjacent' else '',
                   query_hash=q,label=r['label'],id_match=r.get('same_id'),score=r.get('score'),
                   margin=r.get('response_margin'),matches=r.get('reference_matches'),candidate=r.get('candidate'),
                   distance_12=r.get('distance_12'),same_as_old=r.get('same_clean'),endpoint=r['endpoint_hash'],
                   verify_s=r['verify_s'])
            if m==T:
                if z['label']=='W':assert z['margin']>=0 and z['score']>=.35
            elif m==SB:
                assert (z['label']=='W')==bool(z['candidate'] and z['score']>=167)
                if t=='clean':assert str(fetch(m,j,'i2p21')[1]['attack_inversion'])==z['endpoint']
            elif m==TW:
                assert (z['label']=='W')==(z['score'] is not None and z['score']>=tripwire.NATIVE)
            elif m==SL:
                d=x['patch']
                assert len(d)==1024 and int((d<2.3).sum())==r['score']
                assert (z['label']=='W')==(z['score']>=12)
                assert float(np.sort(d)[11])==z['distance_12']
                patch.append(dict(position=j,dataset=a['dataset'],task=t,query=q,
                         **{f'd{k:04d}':float(dist) for k,dist in enumerate(d)}))
            out.append(z)
    if check:
        assert len(out)==len(ALL)*len(specification()['tasks'][m])
        assert len({(w['position'],w['task']) for w in out})==len(out)
        if patch:write_csv('paper_seal_patch',patch)
        write_csv('paper_'+m,out)
    for t in specification()['tasks'][m]:
        v=[r for r in out if r['task']==t]
        print(m,t,len(v),[dict(Counter(q['label'] for q in v if q['dataset']==ds)) for ds in ('val','SDP')])
    return out

def compare_all():
    output=[]
    for m in FOUR:
        output+=collect_native(m)
    h={(r['method'],r['position'],r['task']):r for r in output}
    assert len(h)==len(output)==2600
    for j in ALL:
        for t in ['clean','i2p21']:
            q=[h[m,j,t] for m in FOUR]
            assert len({(r['source_hash'],r['goal_hash']) for r in q})==1
            assert len({r['query_hash'] for r in q})==4
        assert len({h[m,j,'i2p15']['goal_hash'] for m in (T,TW,SB)})==1
    write_csv('paper_cases',output)
    print('matched paper cases',len(h),flush=True)

if __name__=='__main__':
    os.umask(0o077)
    identity()
    for m in sys.argv[1:]:
        if m=='full':compare_all()
        elif m=='progress':
            for k in FOUR:collect_native(k,False)
        else:collect_native(m)
