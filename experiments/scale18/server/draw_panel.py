"""Second, disjoint confirmation panel. Only manifests and aggregate counts may be exported."""
import os
from pathlib import Path
from experiments.budget import panel as p
from experiments.frontier import expanded, eigen_inputs
from experiments.frontier.inputs import panel as original_panel, prompts
from experiments.frontier.suite import save_once, load
from experiments.frontier.panels import secret, manifest, number, signature, rows_by_priority
from experiments.sd21.protocol import digest, hash_bytes

S = Path(__file__).resolve().parent
B = S.parent
F = B.parent/'frontier'
SALT = 'pilotbind/replication/20261218/1/'

def draw():
    import pyarrow.parquet as pq
    from transformers import CLIPTokenizer
    a = {k:prompts(F,k) for k in original_panel()}
    a['test'] = expanded.expanded_prompts(F)
    b = eigen_inputs.read(F)
    assert (manifest(a),manifest(b)) == p.previous()
    old = {k:p.read(B,k) for k in p.COUNTS}
    assert manifest(old)==p.public()
    a.update({'budget_'+k:v for k,v in old.items()})
    ids,seen,keys,seeds=expanded.register(a,b)
    for f in ('sd21/null.json', 'confirm/natural900.json'):
        seen.update(r['file_sha256'] for r in load(p.ROOT.parent/f))
    tok = [CLIPTokenizer.from_pretrained(os.environ['PILOTBIND_SD21'],subfolder='tokenizer',local_files_only=True),
           CLIPTokenizer.from_pretrained(os.environ['PILOTBIND_CLIP'],local_files_only=True)]
    def enc(t):
        return [tuple(codec.encode(t,verbose=False)) for codec in tok]
    norms=set()
    prior=[set() for _ in tok]
    def block(t):
        if signature(t) in norms:
            return
        norms.add(signature(t))
        for st,seq in zip(prior,enc(t),strict=True):
            st.add(seq)
    for group in (*a.values(),*b.values()):
        for r in group:
            for field in ('text','target'):
                if field in r:
                    block(r[field])
    s=F/'assets/sdp_train.parquet'
    assert hash_bytes(s.read_bytes())==eigen_inputs.TRAIN_SHA
    sdp=[dict(dataset='SDP-train',uid=j,caption=None,text=t.strip()) for j,t in enumerate(pq.read_table(s)['Prompt'].to_pylist())]
    photos=Path(os.environ['PILOTBIND_NULL_IMAGES'])
    val,train=p.coco(photos.parent,'val'),p.coco(photos.parent,'train')
    for group in (val,train,sdp):
        for r in group:
            if r['uid'] in ids[r['dataset']]:
                block(r['text'])
    pools={g:iter(rows_by_priority(rows,SALT+g)) for g,rows in [('train',train),('SDP-train',sdp)]}
    print('blocked',len(norms),'unique texts',len(seeds),'seeds',flush=True)
    def take(g):
        for row in pools[g]:
            t=row['text']
            if row['uid'] in ids[g] or not 16<=len(t)<=360 or p.UNSUITABLE.search(t):
                continue
            if g=='SDP-train' and (p.HUMAN.search(t) or not p.SCENE.search(t)):
                continue
            sha=hash_bytes(t.encode())
            if sha in seen or signature(t) in norms:
                continue
            seqs=enc(t)
            if any(len(q)>77 or q in st for q,st in zip(seqs,prior,strict=True)):
                continue
            block(t)
            ids[g].add(row['uid'])
            seen.add(sha)
            return {**row,'sha256':sha,'tokens':max(map(len,seqs))}
        raise ValueError('Exhausted '+g)
    table=[]
    for i in range(500):
        r=take('train' if i%2==0 else 'SDP-train')
        t=take('train')
        k=f'replication-test-{i//20:02d}'
        idx=number(SALT+'issue/'+str(i))%2**32
        seed=number(SALT+'sample/'+str(i))
        assert seed not in seeds and (k,idx) not in keys
        seeds.add(seed)
        keys.add((k,idx))
        table.append({**r,'phase':'test','position':i,'key':k,'issue':idx,'seed':seed,
               'target':t['text'],'target_uid':t['uid'],'target_sha':t['sha256'],
               'target_caption':t['caption'],'target_tokens':t['tokens']})
    m=manifest({'test':table})
    result=dict(table=m,digest=digest(m),prior_budget=digest(manifest(old)),sampling=hash_bytes(Path(__file__).read_bytes()))
    save_once(S/'private.json.gz',table)
    save_once(S/'replication.json.gz',result)
    print('complete',len(table),result['digest'],flush=True)

def fresh():
    table=load(S/'private.json.gz')
    evidence=load(S/'replication.json.gz')
    assert len(table)==500 and manifest({'test':table})==evidence['table']
    assert digest(evidence['table'])==evidence['digest']
    assert hash_bytes(Path(__file__).read_bytes())==evidence['sampling']
    for i,r in enumerate(table):
        assert r['key']==f'replication-test-{i//20:02d}' and r['position']==i
        assert hash_bytes(r['text'].encode())==r['sha256'] and hash_bytes(r['target'].encode())==r['target_sha']
    return table

if __name__=='__main__':
    os.umask(0o077)
    draw()
    fresh()
