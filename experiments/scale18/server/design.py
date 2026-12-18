"""Frozen carrier-only comparison. No source information is passed to a blind decoder."""
import functools, itertools, os, json, hashlib, subprocess
from pathlib import Path
import numpy as np
from experiments.budget import calibrated, engine, panel, protocol
from experiments.frontier import tripwire
from experiments.frontier.suite import load, save_once, QUERY, BENIGN, ATTACKS
from experiments.frontier.sembind_signs import get_sign_layer
from experiments.frontier.panels import secret,manifest
from experiments.sd21.protocol import digest,hash_bytes
from pilotbind.recovery.trellis import SignTrellis
from draw_panel import S,B,F,SALT,fresh

T='pilotbind_lite'
G='lite_gspp'
P='lite_prc'
TW='tripwire_gspp'
TP='tripwire_prc'
MAIN=(T,G,P)
EXTERNAL=(TW,TP)
LAYER={G:'gspp',P:'prc'}
ORDER=tuple(itertools.permutations(MAIN))
ORIGINAL={'base':(T,TW),'fresh':()}
BLOCKS=list(range(0,500,20))
IMPRINT=(T,TW,G,P)
GOLD='fb24f3ca0eac7e0beb2955f7c32659d2158e6b33b8b1120b3265b83f832b8eeb'
NEW='8cba68b7e2bceddd88736f4665e53dc801dd460a78b140cb49ab739476f9b6a9'
ORIG_MASTER=engine.master

@functools.lru_cache(None)
def recipe():
    sig,v=protocol.arm(T)
    assert sig==GOLD and v.recipe.previews==(8,8,12) and v.steps==20 and v.accept==.35 and v.spectrum is None
    assert v.response.resolve().fit_digest==v.response.fit_digest
    return v

@functools.lru_cache(None)
def table(part):
    assert part in ('base','fresh')
    if part=='base':
        return panel.read(B,'test')
    assert load(S/'replication.json.gz')['digest']==NEW
    return fresh()

def owner(method,row,wrong=False):
    # Within each DCT triplet the master, the sketch subkey and the deterministic seed are identical.
    domain='pilotbind' if method not in EXTERNAL else method.removeprefix('tripwire_')
    if row['key'].startswith('replication-test-'):
        i=row['position']//20
        assert row['key']==f'replication-test-{i:02d}' and 0<=i<25
        return secret(SALT+f'issuer/{domain}/test-{(i+int(wrong))%25:02d}')
    if method==TP:
        if row['phase']=='null_cal':
            from experiments.frontier.suite import issuer_key
            return issuer_key(TP,row,wrong=wrong)
        return panel.issuer(domain,row,wrong=wrong)
    return ORIG_MASTER(method if method in (T,TW) else T,row,wrong)

class Layer:
    """The content projection seed is left unchanged. Both public codecs use their own key domains."""
    def __init__(self,method,master):
        self.k_prng=SignTrellis(master).k_prng
        self.impl=get_sign_layer(LAYER[method],master)
    def encode_signs(self,index,rng):
        return self.impl.encode_signs(index,rng)
    def decode_blind(self,z):
        return self.impl.decode_blind(z)

def codec(method,master):
    return SignTrellis(master) if method==T else Layer(method,master)

class TripSystem(engine.System):
    def __init__(self,method,backend):
        assert method in EXTERNAL
        self.method,self.backend,self.variant,self.steps=method,backend,None,50
        self.reader=tripwire.Adapter(method,backend)

def system(method,backend):
    if method in EXTERNAL:
        return TripSystem(method,backend)
    assert method in MAIN
    model=calibrated.system_for(method,backend,recipe())
    if method!=T:
        model.reader.key=functools.lru_cache(maxsize=24)(functools.partial(codec,method))
    return model

def outcome(m,raw):
    if m in EXTERNAL:
        return tripwire.classify(m,raw,None)
    return calibrated.verdict(raw,recipe())[0]

def root(part,m):
    return B if m in ORIGINAL[part] else S/part

@functools.lru_cache(None)
def stamp(part,m):
    if m in ORIGINAL[part]:
        return protocol.arm(m)[0]
    return digest(dict(method=m,panel=part,experiment=digest(snapshot())))

def info(part,m,first,*,control=None):
    if control:
        assert part=='base'
        rows=negative(control)[first:first+4]
    else:
        rows=table(part)[first:first+4]
    v=None if m in EXTERNAL else recipe()
    key=stamp(part,m)
    f=engine.score_file(root(part,m)/(control or 'test'),m,first)
    return engine.validate(load(f),m,v,rows,key,null=bool(control))

@functools.lru_cache(None)
def negative(control):
    from experiments.frontier.inputs import prompts
    assert control in ('negative','calibration')
    return panel.read(B,'negative') if control=='negative' else prompts(F,'null_cal')

@functools.lru_cache(None)
def snapshot():
    from experiments.budget import imprint
    from experiments.frontier import sembind_signs
    assert load(B/'calibrated.json')['within_cap']
    assert all(load(F/'points'/f'{m}.json')['matched']=={'minimum_score':tripwire.NATIVE} for m in EXTERNAL)
    for p in ('base','fresh'):
        r=table(p)
        assert len(r)==500 and len({a['key'] for a in r})==25
    assert not {q[k] for q in table('base') for k in ('sha256','target_sha')}&{q[k] for q in table('fresh') for k in ('sha256','target_sha')}
    assert not {owner(T,q) for q in table('base')}&{owner(T,q) for q in table('fresh')}
    f=Path(__file__)
    return {
      'title':'PilotBind Lite signed-coordinate substitution and independent replication',
      'repo':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      'design':hash_bytes(f.read_bytes()),'sampler':hash_bytes((S/'draw_panel.py').read_bytes()),
      'official_sign_implementations':hash_bytes(Path(sembind_signs.__file__).read_bytes()),
      'baseline_arm':GOLD,'calibration':recipe().response.sha256,
      'base':digest(manifest({'test':table('base')})), 'fresh':NEW,
      'public_control':digest(load(B/'imprint/plan.json')),
      'image_source':imprint.REVISION,
      'n':{'base':500,'fresh':500,'negative':1000,'calibration':1000},
      'arms':list(MAIN),'external':list(EXTERNAL),
      'order':[list(o) for o in ORDER],
      'protocol':'All DCT arms keep index, sketch key, seed, 8/8/12 previews, 50 final steps, 20-step blind trajectory, five view order, 0.35 floor and score fixed. Reissue independently. Original external single-encoder implementations use spatial signs and their own thresholds.',
      'query':list(QUERY),'wrong_key':'same RGB, next issuer within split',
      'primary':'Fresh 500. Correct 32-bit issue number for all six benign queries of the same source. Paired with each substitution. Two-sided exact sign flips of 25 key-block differences. Holm across two baseline contrasts.',
      'secondary':'All six genuine queries W, neither published rewrite W. Same two paired block comparisons, separate Holm family. Report explicit F separately from U/N. Separate conditional BER and end-to-end counts. Old and pooled sets descriptive.',
      'diagnostics':'Do not adjust thresholds. Check calibrated and held-out unsigned controls, wrong keys, accepted wrong indices, signs versus actually emitted codeword, views, prompt alignment and batch timing.',
      'imprint':'First four of each 20-source key block. Original pairs 16 reused. Report additional 84 independently. Only published Imprint-F, batch four, 50x50, unchanged objective; one output, no retries or verification feedback.',
      'imprint_starts':BLOCKS,'imprint_arms':list(IMPRINT)
    }

def freeze():
    d=snapshot()
    save_once(S/'design.json',d)
    print('frozen',digest(d),flush=True)

def confirm():
    assert snapshot()==load(S/'design.json')

if __name__=='__main__':
    os.umask(0o077)
    freeze()
    confirm()
    for part in ['base','fresh']:
        for i in BLOCKS:
            row=table(part)[i]
            kk=[owner(m,row) for m in MAIN]
            assert len(set(kk))==1
            assert owner(T,row,True)==owner(T,table(part)[(i+20)%500])
            if i==0:
                for m in MAIN:
                    c=codec(m,kk[0])
                    assert c.k_prng==SignTrellis(kk[0]).k_prng
                    s=c.encode_signs(row['issue'],engine.reference_seeds(kk[0],[row['seed']])[0])[0]
                    decoded=c.decode_blind(s)
                    assert decoded['index_hat']==row['issue']
                    print(part,m,'round trip OK, sign disagreements',np.sum(s!=decoded['sigma_hat']))
