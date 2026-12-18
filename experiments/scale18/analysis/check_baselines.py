"""Published sign-only comparisons on a historical, separate sample."""
from recount_scale import *

def archive():
    data=read('archive_context')
    meta=json.loads((D/'archive_summary.json').read_text(encoding='utf-8-sig'))
    methods=('gspp','prc','prc512',SB,'prc_s','prc512_s',TW,'tripwire_prc',SL,'seal42')
    assert set(meta['methods'])==set(methods) and len(data)==35600
    pts={(r['method'],int(r['position']),r['task']):r for r in data}
    assert len(data)==len(pts)
    assert len({r['query_hash'] for r in data if r['phase']=='null_test'})==1000
    out=[]
    for m in methods:
        positions=sorted(int(r['position']) for r in data if r['method']==m and r['task']=='clean')
        assert positions==list(range(len(positions))) and len(positions) in (200,500)
        for group in ('matched200','no_repeated_aux','complete'):
            ids=[i for i in positions if (group=='complete' or i<200 and (group!='no_repeated_aux' or i not in meta['excluded_aux']))]
            assert len(ids)=={'matched200':200,'no_repeated_aux':198,'complete':len(positions)}[group]
            for domain in ('all','COCO','SDP'):
                sub=[i for i in ids if domain=='all' or pts[m,i,'clean']['dataset'].startswith('SDP')==(domain=='SDP')]
                key=lambda i,t:pts[m,i,t]
                yes_w=lambda i,t: key(i,t)['label']=='W'
                def count(tt,verdict='W'):return sum(key(i,t)['label']==verdict for i in sub for t in tt)
                original=key(0,'clean')
                b=sum(all(yes_w(i,t) for t in BEN) and not any(yes_w(i,t) for t in LEGACY) for i in sub)
                out.append(dict(method=m,group=group,dataset=domain,n=len(sub),clean=count(['clean']),edits=count(BEN[1:]),normal=count(BEN),rewrites=count(LEGACY),
                         sd21=count(LEGACY[:1]),sd15=count(LEGACY[1:]),joint=b,
                         F=count(LEGACY,'F') if yes(original['has_alert']) else '',
                         W_but_wrong=sum(yes_w(i,t) and not yes(key(i,t)['same_id']) for i in sub for t in (*BEN,*LEGACY)) if yes(original['has_id']) else '',
                         unmarked=sum(yes_w(i,'unmarked') for i in range(1000)) if domain=='all' else ''))
    write('prior_sign_only',out)
    for v in out:
        if v['dataset']=='all' and v['group']=='matched200':
            print(v['method'],v['normal'],v['rewrites'],v['sd21'],v['sd15'],v['F'])
if __name__=='__main__':archive()
