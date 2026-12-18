"""Finite manifest for a single expanded experiment. Only the four designated research devices are eligible."""
import fcntl, os, sys, subprocess, time, json, collections, argparse
from pathlib import Path
from fair_design import *
from experiments.frontier.batch import idle
from dataclasses import dataclass

@dataclass
class Task:
    args:list
    needs:list
    gpu:bool=True

def manifest_jobs():
    tasks={}
    def add(key,args,after=(),gpu=True):
        assert key not in tasks
        tasks[key]=Task(str(args).split(),list(after),gpu)
        return key
    for p,m in [('base',G),('base',P),('fresh',T),('fresh',G),('fresh',P)]:
        add('sign_'+p+'_'+m,'sign_audit.py '+p+' '+m+' 0 500',[p+'-issued'],False)
    for m in (SB,TW,SL,T):
        add('orig15_'+m,f'fair_run.py sd15 base {m} 0 500')
    for m in (SB,TW,SL):
        add('release_'+m,f'fair_run.py signed fresh {m} 0 500')
    add('cal','run_scale.py calibration base 0 1000 lite_gspp lite_prc')
    add('neg','run_scale.py negative base 0 1000 lite_gspp lite_prc')
    add('base50',f'fair_run.py {TAG} base {T} 0 500',['orig15_'+T])
    add('base_null',f'fair_run.py null base {T} 0 1000')
    add('score_rule','fair_evidence.py train',['orig15_'+m for m in FOUR]+['base50','base_null'],False)
    for m in FOUR:
        a=('release_'+m if m!=T else 'fresh-issued')
        add('fresh15_'+m,f'fair_run.py sd15 fresh {m} 0 500',[a])
    add('fresh50',f'fair_run.py {TAG} fresh {T} 0 500',['fresh15_'+T])
    for m in (*FOUR,G,P):
        add('freshnull_'+m,f'fair_run.py null fresh {m} 0 1000')
    add('fair_report','fair_evidence.py report',['score_rule','fresh50']+['fresh15_'+m for m in FOUR]+['freshnull_'+m for m in FOUR],False)
    for p in ('base','fresh'):
        add('ref_'+p,f'reference_diagnostic.py {p} 0 500 {G} {P}',[p+'-issued'])
        add('clip_dct_'+p,f'run_scale.py align {p} 0 500 {G} {P}',[p+'-issued'])
    for p in ('base','fresh'):
        for m in FOUR:
            add('clip_'+p+'_'+m,f'fair_run.py quality {p} {m} 0 500',[('orig15_' if p=='base' else 'fresh15_')+m])
    add('fair_clip','fair_evidence.py clip',['clip_'+p+'_'+m for p in ('base','fresh') for m in FOUR],False)
    # Primary extension on the historical systems and the decoder sensitivity on matched pixels.
    v100=[]; outs=[]
    for lo in range(0,25,5):
        k=add('vae'+str(lo),f'fair_run.py {REREAD} base {TW} {20*lo} {20*(lo+5)}',['orig15_'+TW])
        v100.append(k)
        a=max(4,lo)
        key=add('imprint_reference_'+str(a),f'imprint_scale.py generate {a} {lo+5} {T} {TW}')
        outs.append(key)
    add('vae_check','fair_evidence.py decoder100',v100,False)
    add('imprint_primary_read',f'imprint_scale.py read 0 25 {T} {TW}',outs)
    add('imprint_primary_data',f'imprint_scale.py results 0 25 {T} {TW}',['imprint_primary_read'],False)
    # Work is split into two-key chunks to keep the remaining runtime balanced.
    sub=[]
    for lo in range(0,25,2):
        for m in (G,P):
            sub.append(add(f'imprint_{m}_{lo}',f'imprint_scale.py generate {lo} {min(25,lo+2)} {m}',['base-issued']))
    add('imprint_code_read',f'imprint_scale.py read 0 25 {G} {P}',sub)
    add('imprint_final',f'imprint_scale.py results 0 25 {T} {TW} {G} {P}',['imprint_primary_data','imprint_code_read','neg'],False)
    return tasks

def now():
    return time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime())

def run(devices,execute):
    verified()
    assert len(set(devices))==4 and all(v.startswith('GPU-') for v in devices)
    tasks=manifest_jobs()
    before={'base-issued','fresh-issued'}
    assert all(set(j.needs)<=set(tasks)|before for j in tasks.values())
    if not execute:
        print(len(tasks),sum(t.gpu for t in tasks.values()))
        for k,t in tasks.items():
            assert (S/t.args[0]).is_file()
        return
    path=S/'measure_state.json'
    logs=S/'jobs'
    logs.mkdir(exist_ok=True)
    cfg={k:vars(v) for k,v in tasks.items()}
    save_once(S/'measure_manifest.json',cfg)
    ready=set()
    retries=collections.Counter()
    active={};child={};failed={};completed={}
    if path.is_file():
        z=load(path)
        if z['active']:
            raise RuntimeError('Existing active work requires a manual status check')
        completed=z['completed']
        ready.update(completed)
    launched=time.monotonic()
    def record():
        f=path.with_suffix('.part')
        f.write_text(json.dumps(dict(process=os.getpid(),updated=now(),total=len(tasks),active=active,
                           failed=failed,completed=completed,prerequisites=sorted(ready&before)),sort_keys=True))
        f.replace(path)
    def check_issue():
        for part,arms in [('base',(G,P)),('fresh',MAIN)]:
            name=part+'-issued'
            if name not in ready and all(engine.score_file(root(part,m)/'test',m,i).exists() for m in arms for i in range(0,500,4)):
                ready.add(name)
    record()
    while True:
        check_issue()
        for k in list(child):
            returncode=child[k].poll()
            if returncode is None:
                continue
            del child[k]
            info=active.pop(k)
            info['end']=now()
            info['exit']=returncode
            print(now(),'end',k,returncode,flush=True)
            if returncode==0:
                ready.add(k)
                completed[k]=info
            else:
                tail=(logs/info['log']).read_bytes()[-6000:]
                retries[k]+=1
                busy=any(s in tail for s in (b'GPU is in use',b'Unexpected concurrent use'))
                if not busy or retries[k]>2:
                    failed[k]=info
            record()
        todo=[k for k,v in tasks.items() if k not in ready and k not in active and k not in failed and set(v.needs)<=ready]
        if not todo and not active and before<=ready:
            break
        if time.monotonic()-launched>23*3600 and not active:
            break
        occupied={v['device'] for v in active.values()}
        cpu_count=sum(v['device'] is None for v in active.values())
        prior=load(F/'batch/status.json')
        old_done=prior['status'] in ['complete','incomplete'] and not prior['running']
        slots=[]
        # Existing large jobs retain their cards until exit. Leave the fourth card for the other study.
        for i in (0,1,2,3):
            if devices[i] in occupied or (i==3 and not old_done):
                continue
            if i<3:
                starter=['repl240','repl260','pair500'][i]
                if 'complete ' not in (S/'log'/(starter+'.log')).read_text(errors='ignore')[-500:]:
                    continue
            if idle(devices[i]):
                slots.append(devices[i])
        for k in todo:
            t=tasks[k]
            if t.gpu:
                if not slots:continue
                dev=slots.pop(0)
            else:
                if cpu_count>=2:continue
                dev=None;cpu_count+=1
            log=logs/(k+'_'+str(time.time_ns())+'.log')
            with log.open('xb') as stream:
                proc=subprocess.Popen([sys.executable,'-u',str(S/t.args[0]),*t.args[1:]],cwd=B.parents[1],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev or ''),stdin=subprocess.DEVNULL,
                    stdout=stream,stderr=subprocess.STDOUT,pass_fds=(handle.fileno(),))
            active[k]=dict(device=dev,pid=proc.pid,start=now(),log=log.name)
            child[k]=proc
            print(now(),'start',k,proc.pid,dev,flush=True)
            record()
        record()
        time.sleep(10 if active else 30)
    record()
    print(now(),'finished',len(completed),len(tasks),'failed',list(failed),flush=True)

if __name__=='__main__':
    os.umask(0o077)
    with (S/'measurement.lock').open('ab') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(sys.argv[2:],sys.argv[1]=='execute')
