"""Paired verification-only sensitivity with SemBind's public order-zero inversion.
Source release, distortions, cover, signing rule and semantic masker stay unchanged.
"""
import argparse,importlib.util,os,sys,time
from pathlib import Path
from fair_run import *
from fair_evidence import write_csv
from experiments.frontier.recover import save
from pilotbind.images import offline_gpu

SRC=S/'sem_official'
DIAG=Q/'sembind_author'
REV='337c9f90a150157ac1d410208ae20e6530ca8cdd'
FILES={'inversion.py':'dcf0dd6e9b5af1e64c24fe5c3c16473be54f1936c44da096f85b0437bf2fb14b',
       'src/inverse_stable_diffusion.py':'64027a1a974bb018d8569fa670802996e6ed0a87ba94f9151f574dd33326ef17',
       'src/modified_stable_diffusion.py':'fc4ac3795d51821c0a7a10fb57c28ecb414cc47e4af5629e6bfdaaccdc709ba2',
       'src/optim_utils.py':'d96765a945a6d26514799bc6d8da0afc74f63a3482ff02e4ebd9391eb0dde344',
       'dpm_0214.py':'880b84369dbb3e201365e0d216a0be84d429d1f369c6a5045a0b1616b28e7913'}
TYPES=('clean','reprompt_sd21',OLD,REP)

def imported():
    for k,h in FILES.items():
        assert hash_bytes((SRC/k).read_bytes())==h,k
    sys.path.insert(0,str(SRC))
    try:
        import inversion
    finally:
        sys.path.pop(0)
    assert Path(inversion.__file__).resolve()==SRC/'inversion.py'
    name='diffusers.schedulers.sembind_dpm0214'
    spec=importlib.util.spec_from_file_location(name,SRC/'dpm_0214.py')
    lib=importlib.util.module_from_spec(spec)
    sys.modules[name]=lib
    spec.loader.exec_module(lib)
    kwargs=dict(beta_end=.012,beta_start=.00085,beta_schedule='scaled_linear',num_train_timesteps=1000,prediction_type='epsilon',steps_offset=1,trained_betas=None,solver_order=1)
    new=inversion.DPMSolverMultistepScheduler(**kwargs)
    prev=lib.DPMSolverMultistepScheduler(**kwargs)
    new.set_timesteps(50);prev.set_timesteps(50)
    for field in ['timesteps','alpha_t','sigma_t','lambda_t']:
        x=getattr(new,field).cpu().numpy()
        y=getattr(prev,field).cpu().numpy()
        assert np.allclose(x,y,rtol=1e-5,atol=1e-6),field
    inversion.DPMSolverMultistepScheduler=lib.DPMSolverMultistepScheduler
    return inversion

def record():
    return dict(method=SB,revision=REV,sha=FILES,panel=digest(plan()),starts=list(SUBSET),tasks=list(TYPES),
        metric='Published SemBind masker and native GS++ ownership threshold of 167 on the same issued RGB images',
        verification='Public exact_inversion with empty prompt, guidance 3, order 0, solver order 1, 50 steps, decoder_inv=True (100 Adam steps), FP32.',
        compatibility='Diffusers v0.21.4 DPMSolverMultistepScheduler module only, retaining the explicit timestep argument. Not an unmodified end-to-end reproduction.')

def get_block(i,t):
    if t==REP:
        image,tr=read_cache(extra('rgb15','base',SB,i).with_suffix('.npz'),digest(plan()))
        x=load_extra(REP,'base',SB,i)
    else:
        image,tr=check_rgb('base',SB,i,t)
        x=[r for r in release('base',SB,i)['scores'] if r['task']==t]
    assert [r['query'] for r in x]==pixel_digest(image)
    assert [r['trace'] for r in x]==digests(tr)
    return image,x

def path(j,t):
    return DIAG/'endpoints'/t/f'{j:04d}.npz'

def endpoint(j,t,query_hash):
    f=path(j,t)
    with np.load(f,allow_pickle=False) as z:
        assert str(z['identity'])==digest([record(),j,t,query_hash])
        a=z['endpoint']
        assert a.shape==(4,64,64) and a.dtype==np.float32 and np.isfinite(a).all()
        return a,float(z['time'])

def invert(starts,tasks,wait):
    engine.ready(wait)
    torch=offline_gpu()
    inv=imported()
    assets=Assets.from_env(instance_only=True)
    pipe=inv.stable_diffusion_pipe(solver_order=1,model_id=str(assets.sd21),cache_dir=os.environ['HF_HOME'])
    pipe.set_progress_bar_config(disable=True)
    for module in [pipe.vae,pipe.unet,pipe.text_encoder]:
        module.requires_grad_(False).eval()
    origin=time.monotonic()
    for i in starts:
        for t in tasks:
            images,x=get_block(i,t)
            for q,v in zip(images,x,strict=True):
                j=v['position']
                f=path(j,t)
                with exclusive(f):
                    if not f.exists():
                        torch.manual_seed(int(hash_bytes(f'sem-eval/{j}/{t}'.encode())[:15],16))
                        u=time.monotonic()
                        out=inv.exact_inversion(q,prompt='',guidance_scale=3.,num_inference_steps=50,
                           solver_order=1,test_num_inference_steps=50,inv_order=0,decoder_inv=True,
                           model_id=str(assets.sd21),pipe=pipe)
                        z=out.detach().float().cpu().numpy()[0]
                        assert z.shape==(4,64,64) and np.isfinite(z).all()
                        duration=time.monotonic()-u
                        save(f,identity=digest([record(),j,t,v['query']]),endpoint=z,time=duration)
                    _,dt=endpoint(j,t,v['query'])
                print('restored',j,t,round(dt,2),round(time.monotonic()-origin,1),flush=True)
    print('complete invert',len(starts)*4*len(tasks),flush=True)

def verify(starts,tasks,wait):
    engine.ready(wait)
    b=LiteBackend(Assets.from_env())
    reader=model_for(SB,b).reader
    allrows=[]
    for i in starts:
        for t in tasks:
            imgs,prior=get_block(i,t)
            parts=[endpoint(r['position'],t,r['query']) for r in prior]
            keys=[fair_key(SB,table('base')[r['position']]) for r in prior]
            results=reader.score(imgs,[{50:z[0]} for z in parts],keys)
            for x,prod,(_,dt) in zip(prior,results,parts,strict=True):
                j=x['position']
                allrows.append(dict(position=j,block=j//20,dataset=table('base')[j]['dataset'],task=t,
                       query_hash=x['query'],native_cut=167,ddim=regular(SB,x['raw']),author_reader=regular(SB,prod),
                       old_match=x['raw']['matches'],new_match=prod['matches'],author_seconds=dt,
                       old_id=x['raw']['index_hat']==table('base')[j]['issue'],new_id=prod['index_hat']==table('base')[j]['issue']))
        print('re-read',i,len(allrows),flush=True)
    assert starts==SUBSET and tuple(tasks)==TYPES and len(allrows)==400
    write_csv('sem_decoder',allrows)
    for t in tasks:
        a=[r for r in allrows if r['task']==t]
        print(t,len(a),sum(r['ddim']=='W' for r in a),sum(r['author_reader']=='W' for r in a),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['register','invert','verify'])
    p.add_argument('--first',type=int,default=0);p.add_argument('--stop',type=int,default=25)
    p.add_argument('--wait',type=int,default=21600)
    p.add_argument('--tasks',nargs='+',choices=TYPES,default=TYPES)
    a=p.parse_args()
    os.umask(0o077)
    verified()
    if a.mode=='register':
        imported()
        save_once(DIAG/'design.json',record())
        print('verified',digest(record()))
    else:
        assert load(DIAG/'design.json')==record()
        selected=SUBSET[a.first:a.stop]
        assert selected
        for i in selected:
            for t in a.tasks:get_block(i,t)
        (invert if a.mode=='invert' else verify)(selected,a.tasks,a.wait)
