"""Blocked paired release. No detector outputs enter sampling or issuance."""
from pathlib import Path
import os, json, time, gzip, hashlib
from functools import lru_cache
import numpy as np
from PIL import Image
from experiments.budget import engine, calibrated, protocol
from experiments.frontier import tripwire
from experiments.frontier.panels import manifest, secret, number, signature
from experiments.frontier.controls import pixel_digest, unmarked
from experiments.frontier.suite import BENIGN
from experiments.sd21.protocol import digest,hash_bytes
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend

ROOT=Path(os.environ['ROOT'])
C=ROOT/'cache/paired'
OUT=ROOT/'outputs/paired'
T='pilotbind_lite'
TW='tripwire_gspp'
METHODS=(T,TW)
ARMS=(*METHODS,'unsigned')
SALT='pilotbind/paired/20261221/1/'
TASKS=(*BENIGN,'reprompt_sd21','reprompt_full15')
Q=ROOT/'scalar_thresholds.json'
GOLD='fb24f3ca0eac7e0beb2955f7c32659d2158e6b33b8b1120b3265b83f832b8eeb'

def sha(p):return hash_bytes(Path(p).read_bytes())
def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':')))
    tmp.replace(path)

@lru_cache(None)
def variant():
    sig,v=protocol.arm(T)
    assert sig==GOLD and v.recipe.previews==(8,8,12) and v.steps==20 and v.accept==.35
    assert v.response.resolve().fit_digest==v.response.fit_digest
    return v

class Control(engine.System):
    def __init__(self,backend):
        self.method,self.backend,self.variant,self.steps=TW,backend,None,50
        self.reader=tripwire.Adapter(TW,backend)

def models(b):
    return {T:calibrated.system_for(T,b,variant()),TW:Control(b)}

def key(m,r,wrong=False):
    assert m in METHODS
    domain='pilotbind' if m==T else 'gspp'
    i=r['position']//20
    assert r['key']==f'paired21-test-{i:02d}' and 0<=i<50
    return secret(SALT+f'issuer/{domain}/test-{(i+int(wrong))%50:02d}')

@lru_cache(None)
def cohort():
    rows=json.loads(gzip.decompress((ROOT/'inputs/sealed.json.gz').read_bytes()))
    assert len(rows)==1000
    assert len({r['seed'] for r in rows})==len({r['issue'] for r in rows})==1000
    assert len({signature(r[k]) for r in rows for k in ('text','target')})==2000
    assert len({(r['dataset'],r['uid']) for r in rows}|{('train',r['target_uid']) for r in rows})==2000
    for i,r in enumerate(rows):
        assert r['position']==i and r['dataset']==('train' if i%2==0 else 'SDP-train')
        assert hash_bytes(r['text'].encode())==r['sha256'] and hash_bytes(r['target'].encode())==r['target_sha']
        assert r['seed']==number(SALT+'sample/'+str(i)) and r['issue']==number(SALT+'issue/'+str(i))%2**32
        assert key(T,r)!=key(TW,r) and key(T,r)!=key(T,r,True)
    return rows

def design():
    variant()
    assert sha(Q)=='749fe6c76d6a16ba8ed102d825e53e55a13a578889d86175bc86eb7367b1c7e3'
    return dict(n=1000,groups=50,batch=4,arms=list(ARMS),arm_digest=GOLD,
                panel=digest(manifest({'test':cohort()})),thresholds=sha(Q),
                code=sha(__file__),base=sha(ROOT/'lite.tar'),schedule=list(TASKS),
                wrong_key='next group (cyclic)',unsigned='same prompt and public seed',
                primary='joint accept all six normal and reject both Reprompt, common 50',
                secondary=['joint native','benign acceptance, common 50','rewrite acceptance, common 50',
                           'correct identifiers','unmarked and wrong-key acceptances'],
                statistics='paired sign flips by key block, 50000 paired cluster bootstrap draws; Holm for three secondary efficacy tests',
                seed=20261221,order='alternating 20-source blocks between cards, rotating three methods by batch')

def locked():
    plan=design()
    assert json.loads((OUT/'allocation.json').read_bytes())==plan
    return digest(plan)

def setup():
    C.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'allocation.json').exists():write(OUT/'allocation.json',design())
    print('locked',locked(),design()['panel'])

def batches():
    card=int(os.environ['CARD'])
    assert card in (4,5)
    return [i for i in range(0,1000,4) if (i//20)%2==card-4]

def batchfile(i):return C/f'issued_{i:04}.npz'

def load(i,stamp):
    with np.load(batchfile(i),allow_pickle=False) as f:
        assert str(f['stamp'])==stamp and int(f['position'])==i
        data={k:[Image.fromarray(x) for x in f[k]] for k in ARMS}
        assert f['pixels'].tolist()==[pixel_digest(data[k]) for k in ARMS]
        return data

def main():
    stamp=locked()
    jobs=batches()
    begin=time.monotonic()
    b=LiteBackend(Assets.from_env(transfer=False))
    systems=models(b)
    print('loaded',os.environ['CARD'],stamp,round(time.monotonic()-begin,2),flush=True)
    for j,i in enumerate(jobs):
        dest=batchfile(i)
        if dest.exists():
            load(i,stamp)
            continue
        rows=cohort()[i:i+4]
        order=(i//4)%3
        data={}
        times={}
        for m in ARMS[order:]+ARMS[:order]:
            if m=='unsigned':
                imgs,dt=engine.timed(b,b.generate,[r['text'] for r in rows],np.stack([unmarked(r['seed']) for r in rows]))
            else:
                imgs,dt=engine.timed(b,systems[m].generate,rows,[key(m,r) for r in rows])
            assert len(imgs)==4
            data[m]=np.stack([np.asarray(im) for im in imgs])
            times[m]=dt
        pixels=[pixel_digest([Image.fromarray(x) for x in data[m]]) for m in ARMS]
        assert len(set(sum(pixels,[])))==12
        tmp=dest.with_suffix('.tmp.npz')
        np.savez(tmp,stamp=stamp,position=i,pixels=pixels,card=os.environ['CARD'],
                 timings=json.dumps(times),peak=b.torch.cuda.max_memory_allocated(),**data)
        tmp.replace(dest)
        load(i,stamp)
        print('issued',j+1,len(jobs),i,round(time.monotonic()-begin,2),flush=True)
    print('finished',len(jobs),flush=True)

if __name__=='__main__':main()
