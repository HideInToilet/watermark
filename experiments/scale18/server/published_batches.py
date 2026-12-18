"""Run one finite experiment on the four assigned devices, preserving finished batches."""
from native_design import *
from experiments.frontier.batch import idle
import measure
from article_imprint import PRIMARY,stamp_impact
import sem_native
from native_edits import spec as edit_spec
import fcntl,subprocess,collections
from dataclasses import dataclass

J=N/'jobs'
@dataclass
class Item:
    args:list
    deps:list
    gpu:bool
    rank:int
    expected:int

def build():
    d={}
    def add(k,cmd,after=(),*,gpu=True,rank=200,seconds=120):
        assert k not in d
        args=cmd.split() if isinstance(cmd,str) else cmd
        assert (S/args[0]).is_file()
        if not gpu:seconds=0
        d[k]=Item(args,list(after),gpu,rank,seconds)
        return k
    known=measure.manifest_jobs()
    for k,a in known.items():
        if k.startswith(('vae','imprint')):continue
        sec=120
        if k in ('cal','neg','base_null'):sec=600
        if k in ('base50','fresh50'):sec=5250
        if k.startswith('fresh15'):sec=2080
        if k.startswith('freshnull'):sec=560 if k.rsplit('_',1)[-1] in ('lite','gspp','prc','seal') else 260
        if k.startswith('ref_'):sec=720
        if k.startswith('clip_'):sec=85
        rank=70 if k in ('cal','neg','base50','base_null') else 85 if k.startswith('fresh') else 126
        add(k,a.args,a.needs,gpu=a.gpu,rank=rank,seconds=sec)
    add('unsigned','carrier_evidence.py nulls',['cal','neg']+['freshnull_'+m for m in MAIN],gpu=False)
    add('reference','carrier_evidence.py oracle',['ref_base','ref_fresh'],gpu=False)
    add('carrier_clip','carrier_evidence.py clip',['clip_dct_base','clip_dct_fresh','clip_fresh_'+T],gpu=False)
    add('audit','audit_integrity.py main',['fair_report'],gpu=False)
    add('performance','compare_costs.py times',['audit'],gpu=False)
    add('sem_read','sem_native.py verify',['sem-legacy'],rank=0,seconds=180)
    add('paper_export','native_evidence.py full',['paper-'+m for m in FOUR],gpu=False)
    add('paper_clip','native_secondary.py clip',['paper_export'],rank=2,seconds=130)
    add('compare_tw','native_secondary.py decoder',['paper-'+TW],rank=1,seconds=720)
    edits=[]
    for m in FOUR:
        step=5 if m in (SB,TW) else 25
        for j in range(0,50,step):
            rank=10 if j==0 else (65+j//5 if m==SB else 80+j//5 if m==TW else 76)
            e=add('published_edits_'+m+'_'+str(j),f'native_edits.py run {m} --first {j} --stop {j+step}',
                  ['images-'+m+'-'+str(j)],rank=rank,seconds={T:315,TW:2740,SB:2930,SL:1590}[m])
            edits.append(e)
    add('paper_edits','native_edits.py report',edits,gpu=False)
    # The four-query jobs stay independent. Each calls only the published solver.
    for m in (TW,SB,T):
        imp=[]
        for j in range(5):
            rank=(5 if j==0 else 42+j) if m!=T else (15 if j==0 else 49+j)
            imp.append(add('article150_'+m+'_'+str(j),f'article_imprint.py generate article {m} --first {j} --stop {j+1}',
                  ['impact-'+m+'-'+str(j)],rank=rank,seconds=5850))
        add('read150_'+m,f'article_imprint.py verify article {m}',imp+['paper-'+m],rank=6,seconds=1750 if m!=T else 70)
        if m!=SB:
            short=[]
            for j in range(16):
                short.append(add('history50_'+m+'_'+str(j),f'article_imprint.py generate history {m} --first {j} --stop {j+1}',
                     rank=122+j,seconds=1965))
            add('pair_check_'+m,f'article_imprint.py repair history {m}',['paper-'+m],rank=12,seconds=30)
            add('evaluate50_'+m,f'article_imprint.py verify history {m}',short+['pair_check_'+m]+imp,rank=8,seconds=200)
    add('published_impact','article_imprint.py report article '+TW+' '+SB+' '+T,['read150_'+m for m in (TW,SB,T)],gpu=False)
    add('history_impact','article_imprint.py report history '+T+' '+TW,['evaluate50_'+m for m in (TW,T)],gpu=False)
    supplementary=[]
    for j in range(0,100,20):
        supplementary.append(add('descriptor_'+str(j),f'descriptor_omission.py run {j} {j+20}',rank=144,seconds=1320))
    add('descriptor_report','descriptor_omission.py report 0 100',supplementary,gpu=False)
    return d

def before():
    return {'base-issued','fresh-issued','sem-legacy'}|{'paper-'+m for m in FOUR}|{
        'images-'+m+'-'+str(j) for m in FOUR for j in range(0,50,5 if m in (SB,TW) else 25)}|{
        'impact-'+m+'-'+str(j) for m in (TW,SB,T) for j in range(5)}

def gates():
    r={'base-issued','fresh-issued'}
    if all(sem_native.path(j,t).exists() for j in ALL if j%20<4 for t in sem_native.TYPES):r.add('sem-legacy')
    for m in FOUR:
        if all(score_path(m,i).is_file() for i in BLOCKSTRIDE):r.add('paper-'+m)
        step=5 if m in (SB,TW) else 25
        for j in range(0,50,step):
            if all(path(m,i+p,'clean').exists() for i in BLOCKSTRIDE[j:j+step] for p in range(4)):
                r.add('images-'+m+'-'+str(j))
        if m==SL:continue
        for j in range(5):
            if all(path(m,i,'clean').exists() for i in PRIMARY[4*j:4*j+4]):r.add('impact-'+m+'-'+str(j))
    return r

def check():
    verified()
    assert load(N/'edits'/'design.json')==edit_spec()
    stamp_impact()
    d=build()
    universe=set(d)|before()
    assert all(set(x.deps)<=universe for x in d.values())
    level=before()
    for _ in range(20):
        level|={k for k,t in d.items() if set(t.deps)<=level}
    assert level==universe
    original=load(S/'measure_manifest.json')
    for k in set(d)&set(original):
        expected=original[k]
        assert expected==dict(args=d[k].args,needs=d[k].deps,gpu=d[k].gpu)
    print('checked',len(d),sum(x.gpu for x in d.values()),'inputs',len(gates()),'plan',identity(),flush=True)
    return d

def now():return time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime())
def run(devices):
    assert len(devices)==len(set(devices))==4 and all(v.startswith('GPU-') for v in devices)
    d=check()
    old=load(S/'measure_state.json')
    assert not old['active'] and not old['failed']
    assert set(old['completed'])<=set(d)
    J.mkdir(exist_ok=True)
    state=N/'batch.json'
    save_once(N/'manifest.json',{k:vars(t) for k,t in d.items()})
    completed=dict(old['completed'])
    if state.is_file():
        prev=load(state)
        assert not prev['active']
        completed.update(prev['completed'])
    expected={'release_'+m for m in [TW,SB,SL]}|{'sign_base_'+m for m in (G,P)}|{'sign_fresh_'+m for m in MAIN}|{'orig15_'+m for m in FOUR}
    assert expected<=set(completed)
    bad={};active={};proc={};tries=collections.Counter()
    def save_state():
        tmp=state.with_suffix('.part')
        tmp.write_text(json.dumps(dict(active=active,completed=completed,failed=bad,total=len(d),pid=os.getpid(),
                  updated=now(),gates=sorted(ready&before())),sort_keys=True))
        tmp.replace(state)
    while True:
        ready=gates()|set(completed)
        for k in list(proc):
            rc=proc[k].poll()
            if rc is None:continue
            del proc[k]
            info=active.pop(k)
            info.update(end=now(),exit=rc)
            if not rc:
                completed[k]=info;ready.add(k)
            else:
                tries[k]+=1
                tail=(J/info['log']).read_bytes()[-3500:]
                if tries[k]>2 or not any(a in tail for a in [b'Unexpected concurrent use',b'GPU is in use']):
                    bad[k]=info
            print(now(),'finished',k,rc,flush=True)
        save_state()
        todo=[k for k,x in d.items() if k not in active and k not in ready and k not in bad and set(x.deps)<=ready]
        if not todo and not active:break
        used={v['device'] for v in active.values()}
        cpu=sum(v['device'] is None for v in active.values())
        slots=[device for device in devices if device not in used and idle(device)]
        for k in sorted(todo,key=lambda k:(d[k].gpu,d[k].rank)):
            spec=d[k]
            if spec.gpu:
                if not slots:continue
                dev=slots.pop(0)
            else:
                if cpu>=2:continue
                cpu+=1;dev=None
            f=J/(k+'_'+str(time.time_ns())+'.log')
            args=spec.args
            with f.open('xb') as stream:
                p=subprocess.Popen([sys.executable,'-u',str(S/args[0]),*args[1:]],cwd=B.parents[1],stdin=subprocess.DEVNULL,
                  env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev or ''),stdout=stream,stderr=subprocess.STDOUT,pass_fds=(handle.fileno(),))
            proc[k]=p;active[k]=dict(start=now(),device=dev,log=f.name,pid=p.pid)
            save_state()
            print(now(),'start',k,p.pid,dev,flush=True)
        time.sleep(6 if active else 18)
    save_state()
    print(now(),'finished',len(completed),len(d),'failed',list(bad),'not run',sorted(set(d)-set(completed)-set(bad)),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='check':
        z=check()
        prior=load(S/'measure_state.json')
        remain={k:t for k,t in z.items() if k not in prior['completed'] and not k.startswith('release_') and t.gpu}
        print('planning hours',round(sum(t.expected for t in remain.values())/3600,2))
    elif sys.argv[1]=='execute':
        with (S/'measurement.lock').open('ab') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[2:])
