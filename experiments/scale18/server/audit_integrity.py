"""Cross-check independent arms, release pairing, key blocks and control separation."""
import os,sys,csv,hashlib,subprocess
from collections import Counter
from fair_design import *
from fair_evidence import write_csv
from experiments.frontier.run import read_cache,digests
from experiments.frontier.controls import pixel_digest
from experiments.budget import imprint

def sample():
    verified()
    seen_id=set()
    seen_key=set()
    used=set()
    rows=[]
    for p in ('base','fresh'):
        z=table(p)
        for j in BLOCKS:
            block=z[j:j+20]
            assert len({r['key'] for r in block})==1
            assert sum(r['dataset'].startswith('SDP') for r in block)==10
            common=owner(T,block[0])
            assert common not in seen_key
            seen_key.add(common)
            for r in block:
                i=r['position']
                assert all(owner(m,r)==common for m in MAIN)
                assert fair_key(SB,r)==fair_key(TW,r)
                assert len({fair_key(m,r) for m in (T,TW,SL)})==3
                assert all(fair_key(m,r,True)!=fair_key(m,r) for m in FOUR)
                assert r['sha256']!=r['target_sha']
                assert r['sha256'] not in used and r['target_sha'] not in used
                used.update([r['sha256'],r['target_sha']])
                assert (common,r['issue']) not in seen_id
                seen_id.add((common,r['issue']))
                rows.append(dict(panel=p,position=i,block=i//20,dataset=r['dataset'],source_hash=r['sha256'],target_hash=r['target_sha'],
                    same_sign_master=1,same_content_seed=1,wrong_key_distinct=1))
    assert len(seen_id)==1000 and len(seen_key)==50 and len(used)==2000
    for d in (unsigned_set(),negative('negative'),negative('calibration')):
        assert len(d)==1000
        assert not used.intersection(r['sha256'] for r in d)
        used.update(r['sha256'] for r in d)
    assert len(used)==5000
    write_csv('sample_checks',rows)
    print('pairing',len(rows),'keys',len(seen_key),'distinct input hashes',len(used))

def main():
    sample()
    manifests=[]
    for part in ('base','fresh'):
        all_sources=set()
        for m in (T,G,P,TW,SB,SL):
            for i in range(0,500,4):
                d=info(part,m,i) if m in MAIN else release(part,m,i)
                sc=d['scores']
                assert len(sc)==36 and len(set(r['query'] for r in sc))==32
                for j in range(4):
                    assert sc[j]['task']=='clean' and sc[j+32]['task']=='wrong_key'
                    assert (sc[j]['query'],sc[j]['trace'])==(sc[j+32]['query'],sc[j+32]['trace'])
                    assert sc[j]['query'] not in all_sources
                    all_sources.add(sc[j]['query'])
                extra15=''
                if m in FOUR:
                    orig=load(extra(REP,part,m,i))
                    assert orig['source']==[x['query'] for x in sc[:4]]
                    assert len(set(orig['inversion']))==4
                    extra15=orig['digest']
                paired50=''
                if m==T:
                    shadow=load_extra(TAG,part,m,i)
                    orig={(q['position'],q['task']):q['query'] for q in sc+load_extra(REP,part,m,i)}
                    assert orig=={(q['position'],q['task']):q['query'] for q in shadow}
                    paired50=digest(shadow)
                manifests.append(dict(panel=part,method=m,first=i,signature=d['stamp'],batch=d['digest'],original_sd21=digest(d['runtime']['clean']['attack_trace']),
                            same_model15=extra15,common50=paired50,probes=len(sc)))
        assert len(all_sources)==3000
    assert len(manifests)==1500
    write_csv('batch_digests',manifests)
    print('valid batches',len(manifests))

def imprint_proof():
    verified()
    import imprint_scale as q
    a=load(q.I/'audit.json.gz')
    assert a['design']==digest(snapshot())
    out=[]; assembled={}
    for m in IMPRINT:
        rows=q.results(m,BLOCKS)
        assert a['rows'][m]==rows
        assert len(rows)==len({r['cover'] for r in rows})==len({r['source'] for r in rows})==100
        for r in rows:
            j=r['position']
            assert assembled.setdefault(j,r['cover'])==r['cover']
            out.append(dict(method=m,**r))
    assert len(assembled)==100
    write_csv('imprint',out)
    print('imprint',len(out),'records for',len(assembled),'distinct cover images')

if __name__=='__main__':
    os.umask(0o077)
    {'sample':sample,'main':main,'imprint':imprint_proof}[sys.argv[1]]()
