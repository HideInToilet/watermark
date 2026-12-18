"""Head-to-head design. The published operating points and the shared one-cutoff analysis are separate."""
from design import *
from experiments.frontier import seal,sembind
from experiments.frontier import inputs
from experiments.frontier.suite import carrier_domain, family
from pilotbind.recovery.verified import agreement
from pilotbind.lite.response import ResponseReader
from experiments.budget import quality

SB='gspp_s'
SL='seal'
FOUR=(T,TW,SB,SL)
Q=S/'fair'
PUBLISHED={T:'frozen 20-step response',TW:tripwire.NATIVE,SB:167,SL:12}
COMMON=(T,TW,SB,SL)
REP='reprompt_full15'
OLD='reprompt_sd15'
CANONICAL=(*BENIGN,'reprompt_sd21',REP)
NEGATIVE_FRESH='null_test'
TAG='content50'
REREAD='decoder100'
SUBSET=tuple(range(0,500,20))

@functools.lru_cache(None)
def unsigned_set():
    rows=inputs.prompts(F,NEGATIVE_FRESH)
    assert len(rows)==1000
    assert len({v['sha256'] for v in rows})==1000
    assert not {v['sha256'] for v in rows}&{a['sha256'] for a in negative('negative')}
    return rows

def fair_key(m,row,wrong=False):
    if row['phase']=='null_test' and row['key'].startswith('neg-'):
        assert not wrong
        return fair_key(m,table('fresh')[20*(row['position']%25)])
    if m in MAIN or m in EXTERNAL:
        return owner(m,row,wrong)
    if row['key'].startswith('replication-test-'):
        block=row['position']//20
        assert m in (SB,SL) and row['key']==f'replication-test-{block:02d}'
        return secret(SALT+f'issuer/{carrier_domain(m,"test")}/test-{(block+int(wrong))%25:02d}')
    return ORIG_MASTER(m,row,wrong)

@functools.lru_cache(None)
def plan():
    confirm()
    assert seal.NATIVE==12 and seal.TAU==2.3
    assert load(B/'protocol.json')['reference_points'][SL]['matched']=={'minimum_matches':2}
    assert load(B/'protocol.json')['reference_points'][SB]['matched']=={'minimum_matches':150}
    for p in ['base','fresh']:
        for i in BLOCKS:
            r=table(p)[i]
            assert fair_key(TW,r)==fair_key(SB,r)
            assert all(fair_key(m,r,True)==fair_key(m,table(p)[(i+20)%500]) for m in FOUR)
    return {
       'parent':digest(snapshot()),'script':hash_bytes(Path(__file__).read_bytes()),'sample':NEW,
       'old_source':digest(manifest({'test':table('base')})),
       'old_negatives':digest(manifest({'negative':negative('negative')})),
       'new_key_negatives':digest(manifest({'negative':unsigned_set()})),
       'methods':PUBLISHED,
       'protocol':'SD 2.1 Base, 512px, order-one DPM final generation, 50 steps and guidance 7.5. Same release prompt, target caption, seed labels, source index where applicable, edits and blinded inputs. RGB released independently. No postselection.',
       'disclosure':'The carrier experiment was already in progress. The fairness extension evaluates existing implementations on a new panel. It uses no new-label information for choosing thresholds. It is an additional analysis, not an independent preregistration.',
       'paper_scope':'Single DINOv2 + SemBind128 Tripwire-WM with GS++ and published SemBind masker, SEAL with per-key salt; native refers to thresholds. Shared-generation and inversion backends differ from some source settings.',
       'primary_readout':'Original operating point for each implementation. Report clean, five edits, each rewrite acceptance and every false pass separately. Joint counts are supplementary.',
       'reprompt':'Basic published Reprompt only. Compare SD 2.1 inversion with SD 1.5 rendering (legacy) to SD 1.5 inversion and rendering, holding the RGB release and COCO target fixed. Report separately.',
       'fixed_reader':'Common 50-step empty DDIM. No VAE optimization. For PilotBind use the four-channel weighted score with unchanged pilot checks and no 44-feature classifier. One score per method.',
       'choice':'Select one threshold separately per method on old 500 x eight canonical conditions and 1000 old negatives. Require zero unmarked accepts on the tuning negatives. Prioritize all-eight, fewer rewrite accepts, more normal accepts, more clean accepts, then higher cutoff. Do not tune on fresh. Include each distinct finite observed score and the next representable cutoff above the maximum.',
       'verification':'Assess those frozen thresholds on 500 fresh releases and a disjoint prior negative bank of 500 natural and 500 generated images, scored with the 25 new keys. Not a claim of identical population FPR.',
       'diagnostics':'Use first four base sources per key for the 100-step VAE decoder sensitivity. Compare the same released pixels; no retries based on results.',
       'sources':['https://arxiv.org/html/2611.25226v1','https://proceedings.mlr.press/v306/zhang26hj.html','https://arxiv.org/abs/2503.12172','https://github.com/and-mill/semantic-forgery']
    }

def verified():
    assert load(Q/'plan.json')==plan()

def base_dir(part,m):
    return B if part=='base' else (root(part,m) if m in MAIN else Q/'fresh')

@functools.lru_cache(None)
def arm_sig(part,m):
    if part=='base':
        return protocol.arm(m)[0]
    if m in MAIN:
        return stamp(part,m)
    return digest([digest(plan()),part,m])

def release(part,m,i):
    data=load(engine.score_file(base_dir(part,m)/'test',m,i))
    return engine.validate(data,m,recipe() if m in MAIN else None,table(part)[i:i+4],arm_sig(part,m))

def folder(part,m,i):
    return engine.pixels(base_dir(part,m)/'test',m,i,arm_sig(part,m))

def model_for(m,b):
    return system(m,b) if m in MAIN+EXTERNAL else engine.System(m,b)

def regular(m,raw):
    if m in MAIN+EXTERNAL:
        return outcome(m,raw)
    return family(m).classify(m,raw,None)

def scalar(m,raw):
    if m==T:
        f=raw.get('fused')
        if raw['index_hat'] is None or not f or f['signed']<5 or f['precision']<3:
            return None
        return float(agreement(f))
    if m==TW:
        return float(raw['score']) if raw['index_hat'] is not None and raw['mismatch'] is not None else None
    if m==SB:
        return float(raw['matches']) if raw['index_hat'] is not None else None
    if m==SL:
        return float(raw['matches'])
    raise KeyError(m)

def extra(tag,part,m,i):
    return Q/tag/part/m/f'{i:04d}.json.gz'

def load_extra(tag,part,m,i):
    x=load(extra(tag,part,m,i))
    assert x['design']==digest(plan()) and x['method']==m and x['panel']==part and x['first']==i
    assert x['digest']==digest({k:v for k,v in x.items() if k!='digest'})
    return x['scores']

if __name__=='__main__':
    os.umask(0o077)
    save_once(Q/'plan.json',plan())
    verified()
    for m in FOUR:
        b=release('base',m,0)
        print(m,regular(m,b['scores'][0]['raw']),scalar(m,b['scores'][0]['raw']))
    print('ready',digest(plan()))
