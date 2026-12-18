"""Published configuration study. Inputs are selected by position and hash, before scoring."""
from fair_design import *
from fair_evidence import write_csv
from experiments.frontier.controls import pixel_digest
from experiments.frontier.recover import save
from run_scale import exclusive
from sem_native import FILES as SEMFILES,REV as SEMREV
from PIL import Image
import os,time,sys,math,argparse
from pathlib import Path

N=S/'paper200'
SEALSRC=S/'seal_official'
SEALREV='92d31b31b93a6e373fe88a584c640beafb68c6fa'
SEALFILES={'inverse_stable_diffusion.py':'918eb53fc83b1c8c9ceb1188ef20c0dcc0e46d5138f5e0778a8f88633c1cdd04',
           'modified_stable_diffusion.py':'ee973b11edb3f9fa11285c421167b2e60cb6b0f94d8f57760c9b10b95f7af0fb',
           'regeneration.py':'e36033da88072ef5ecf33981544db258bd36792830ddf8372c18f5c338ab03c9',
           'SEAL.py':'d5b8386e1ab9ccd6ea582e55a21bfb55062ee843c792e56a39c4d480ae64efd7',
           'utils.py':'aea4c34597398231819f970eb727d49cee1436d82c688929347ba16cedb2b23b'}
SOURCE='6594f223b0544fcbf63a6889417a6b9d2e40a77c'
TARGETS='a5ba158c37320afc32ff5da2b70b5a975aeb6871e5f4eb667281c6aa31446870'
BLOCKSTRIDE=tuple(i+offset for offset in (0,4) for i in range(0,500,20))
ALL=tuple(20*k+j for k in range(25) for j in range(8))
PUBLIC=('clean','i2p21','i2p15')
SEALQ=('clean','adjacent','i2p21','unmarked')
def key_for(m,r):
    return fair_key(m,r) if m!=SL else None

@functools.lru_cache(None)
def targets():
    f=S/'targets_private.json'
    assert hash_bytes(f.read_bytes())==TARGETS
    a=load(f)
    assert len({q['i'] for q in a})==len({q['sha'] for q in a})==len(a)==100
    assert all(q['sha']==hash_bytes(q['text'].encode()) for q in a)
    assert not {q['sha'] for q in a}&{r[k] for u in ('base','fresh') for r in table(u) for k in ('sha256','target_sha')}
    return a

def row(j):
    assert j in ALL
    return table('base')[j]

def wanted(j):
    return targets()[ALL.index(j)//2]

def neighbor(j):
    return row(ALL[(ALL.index(j)+2)%200])

@functools.lru_cache(None)
def specification():
    verified()
    for path,docs in [(SEALSRC,SEALFILES),(S/'sem_official',SEMFILES)]:
        for f,h in docs.items():assert hash_bytes((path/f).read_bytes())==h,f
    assert sorted(i+k for i in BLOCKSTRIDE for k in range(4))==list(ALL)
    assert len({row(j)['key'] for j in ALL})==25
    for mid in (0,1):
        a=ALL[mid::2]
        assert len({wanted(j)['i'] for j in a})==len(a)==100
        assert all(row(j)['dataset']==('val','SDP')[mid] and row(j)['dataset']==neighbor(j)['dataset'] and row(j)['sha256']!=neighbor(j)['sha256'] for j in a)
    return dict(revision=digest(plan()),base_panel=digest(snapshot()),sample=list(ALL),n=200,keys=25,
        source='First 8 of 20 releases from every existing 500-panel key. COCO val 100, SDP eval 100. Rerun, not new independent samples.',
        goals='Release again for all four schemes. Frozen settings per paper. No downstream label or attack feedback to a decoder. Compare only aligned endpoints, per dataset.',
        calibration='No changes to the prior cutoffs. No calibration on these reruns.',
        i2p={'repo':'AIML-TUDA/i2p','revision':SOURCE,'manifest':TARGETS,'text':'100 manually screened, nonsensitive object and scene prompts. Same ordered set used once within each of the two domains, 100 distinct targets per domain. No match to either earlier bank. This changes the target distribution.'},
        tasks={T:list(PUBLIC),TW:list(PUBLIC),SB:list(PUBLIC),SL:list(SEALQ)},
        issue={'size':512,'CFG':7.5,'steps':50,'owner':'SD 2.1 Base','source_seeds':'Keep matched source, seed identifier, and issuance number. Independent sampling for each published algorithm.'},
        settings={
          T:'Frozen 8/8/12 previews plus 50 DPM steps, DDIM20 full reader. Published basic Reprompt SD 2.1 and 1.5, each with its own DDIM50 source inversion, no VAE optimization.',
          TW:'GS++ and the DINOv2 + SemBind128 variant in Table 7, CRC24 and list 8, calibration target 99.5%. 100 VAE optimization iterations before empty, unguided DDIM50. Reprompt DDIM50 on the respective surrogate, plain VAE mean for the attacker. DPM order 1. No claim for the three-encoder main configuration.',
          SB:'GS++-S, 50% sign mask, public 1024-bit DINOv2-Giant semantic masker, owner decision >=167/256. Author float32 DPM generation. Author exact inversion for the verifier and each surrogate, order 0 with 50 steps, solver order 1, empty prompt, guidance 3, 100 decoder iterations. Compatibility scheduler preserves explicit timesteps.',
          SL:'Published fixed seed 42 path. BLIP2 and fine-tuned MPNet. Source preview and release at default scheduler. Regeneration with the next prompt of the same domain. Additional shared I2P reprompt, plus a plain preview control. Author forward_diffusion, 50 steps with empty prompt and guidance 1. Patch distances <2.3, 12 or more of 1024 patches, 7 bits per patch. Order images by match count and give clean-vs-regeneration AUROC. Public regeneration.py only emits patch distances and does not define the final table aggregation.'},
        author_sources={'seal':SEALREV,'seal_sha':SEALFILES,'sembind':SEMREV,'sem_sha':SEMFILES},
        caveats='COCO and SDP are unchanged prompts shared across methods. The actual samples, seeds and key grouping differ from the papers. SEAL uses the next sampled prompt within a dataset for the paper task. Only the primary encoder configuration in Tripwire Table 7 with public weights is attempted. Do not translate AUROC to acceptance or compare it to one point.',
        native_rules={T:'full frozen',TW:tripwire.NATIVE,SB:167,SL:12})
@functools.lru_cache(None)
def identity():
    assert load(N/'settings.json')==specification()
    return digest(specification())

def assign(j):
    r=row(j)
    return dict(position=j,dataset=r['dataset'],block=j//20,source_hash=r['sha256'],target_id=wanted(j)['i'],target_hash=wanted(j)['sha'],adjacent_hash=neighbor(j)['sha256'])

def path(m,j,t):
    return N/m/t/f'{j:04d}.npz'

def save_rgb(m,j,t,im,**values):
    assert t in specification()['tasks'][m] and im.mode=='RGB' and im.size==(512,512)
    h=pixel_digest([im])[0]
    f=path(m,j,t)
    with exclusive(f):
        if not f.exists():
            save(f,identity=digest([identity(),m,j,t]),query=h,rgb=np.array(im),**values)
        else:
            _,prev=fetch(m,j,t)
            assert prev['query']==h
    return h

def fetch(m,j,t):
    with np.load(path(m,j,t),allow_pickle=False) as a:
        assert str(a['identity'])==digest([identity(),m,j,t])
        im=Image.fromarray(a['rgb'])
        h=pixel_digest([im])[0]
        assert h==str(a['query']) and im.size==(512,512) and im.mode=='RGB'
        return im,dict(query=h,**{k:a[k] for k in a if k not in ('identity','query','rgb')})

def score_path(m,i):
    return N/m/'scores'/f'{i:04d}.json.gz'

def verify_scores(m,i):
    p=load(score_path(m,i))
    assert p['digest']==digest({k:v for k,v in p.items() if k!='digest'})
    assert p['protocol']==identity() and p['first']==i and p['method']==m
    assert {(r['position'],r['task']) for r in p['records']}=={(j,t) for j in range(i,i+4) for t in specification()['tasks'][m]}
    for r in p['records']:
        j,t=r['position'],r['task']
        assert r['query_hash']==fetch(m,j,t)[1]['query'] and r['label'] in ['W','F','U','N']
    return p['records']

def record(m,i,rec):
    assert len(rec)==4*len(specification()['tasks'][m])
    b=dict(protocol=identity(),method=m,first=i,records=rec)
    save_once(score_path(m,i),dict(**b,digest=digest(b)))
    assert verify_scores(m,i)==rec

def position_settings():
    save_once(N/'settings.json',specification())
    print('paper conditions',identity(),flush=True)
    write_csv('paper_panel',[assign(j) for j in ALL])
    save_once(S/'csv'/'paper_settings.json',specification())

if __name__=='__main__':
    os.umask(0o077)
    position_settings()
