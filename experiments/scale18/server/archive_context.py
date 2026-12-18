"""Pass-through of previous, distinct paired results for published sign-only and bound variants."""
import os
from fair_design import *
from fair_evidence import write_csv
from experiments.frontier import archive
from experiments.frontier.suite import population,can_identify,tasks_for,can_report,size,issuer_key
from experiments.frontier.outcomes import AUX

def main():
    os.umask(0o077)
    verified()
    h,study,_=archive.read(F/'reports/full')
    assert h['group']=='full'
    print('validated full archive',h['digest'],flush=True)
    names=['gspp','prc','prc512','gspp_s','prc_s','prc512_s',TW,TP,SL,'seal42']
    table0=population('gspp','test')
    assert not {r[k] for r in table0 for k in ('sha256','target_sha')}&{r[k] for v in ['base','fresh'] for r in table(v) for k in ('sha256','target_sha')}
    print('separate source bank',len(table0),flush=True)
    for j in range(200):
        for name in names:
            pp=population(name,'test')[j]
            assert all(table0[j][k]==pp[k] for k in ('position','issue','seed','sha256','target_sha','dataset','key'))
        for aa,bb,cc in [('gspp','gspp_s',TW),('prc','prc_s',TP)]:
            assert issuer_key(aa,table0[j])==issuer_key(bb,table0[j])==issuer_key(cc,table0[j])
    rows=[]
    for m in names:
        x=study[m]
        for phase in ['test','null_test']:
            table_m=population(m,phase)
            assert len(table_m)==(size(m) if phase=='test' else 1000)
            assert len(x[phase])==len(table_m)*len(tasks_for(m,phase))
            for row in x[phase]:
                pos,t,raw=row['position'],row['task'],row['raw']
                ref=table_m[pos]
                if phase=='test' and t=='wrong_key':continue
                label=archive.decision(m,row,x['point']['native'])
                eligible=can_identify(m) and phase=='test'
                rows.append(dict(method=m,phase=phase,position=pos,dataset=ref['dataset'],task=t,has_alert=int(can_report(m)),
                        has_id=int(can_identify(m)),same_id=int(raw.get('index_hat')==ref['issue']) if eligible else '',
                        aux_overlap=int(phase=='test' and pos in AUX),label=label,matches=raw.get('matches',''),query_hash=row['query']))
        z=[q for q in rows if q['method']==m and q['phase']=='test' and q['position']<200]
        a=[q for q in z if q['task'] in BENIGN]
        b=[q for q in z if q['task'] in ATTACKS]
        assert len(a)==1200 and len(b)==400
        print(m,sum(q['label']=='W' for q in a),sum(q['label']=='W' for q in b),sum(q['label']=='F' for q in b),flush=True)
    write_csv('archive_context',rows)
    save_once(S/'csv'/'archive_summary.json',dict(signature=h['signature'],archive=h['digest'],methods={n:h['observations'][n] for n in names},
        excluded_aux=sorted(AUX),common_sources=200,unmarked='Prior bank that is reused with separate new keys for the fresh analysis. Do not pool counts.'))
    print('rows',len(rows))

if __name__=='__main__':main()
