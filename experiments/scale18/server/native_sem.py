"""SemBind GS++-S. Author generation, exact inversion and semantic network. Paired SD 2.1 and SD 1.5 surrogate evaluation."""
from native_design import *
from sem_native import imported
from pilotbind.images import Assets,offline_gpu
import gc

class Author:
    def __init__(self,ver):
        self.ver=ver
        self.torch=torch=offline_gpu()
        self.assets=Assets.from_env(transfer=True)
        self.inv=imported()
        self.name=str(self.assets.sd21 if ver==21 else self.assets.sd15)
        self.pipe=self.inv.stable_diffusion_pipe(solver_order=1,model_id=self.name,cache_dir=os.environ['HF_HOME'])
        self.pipe.set_progress_bar_config(disable=True)
        for module in [self.pipe.vae,self.pipe.unet,self.pipe.text_encoder]:
            module.requires_grad_(False).eval()
        assert self.pipe.vae.dtype==self.pipe.unet.dtype==torch.float32
        if ver==21:
            from transformers import AutoModel
            self.dino=AutoModel.from_pretrained(str(self.assets.dinov2),local_files_only=True,trust_remote_code=False,
                 use_safetensors=True).eval().to('cuda')
            self.adapter=sembind.Adapter(SB,self)
        print('author pipeline',self.ver,flush=True)

    def generate(self,prompts,latents):
        torch=self.torch
        assert len(prompts)==len(latents)
        ans=[]
        for text,z in zip(prompts,latents,strict=True):
            a=torch.tensor(z,device='cuda',dtype=torch.float32)[None,...]
            image,_,_=self.inv.generate(prompt=text,guidance_scale=7.5,num_inference_steps=50,solver_order=1,
                         image_length=512,model_id=self.name,pipe=self.pipe,init_latents=a)
            assert image.mode=='RGB' and image.size==(512,512)
            ans.append(image)
        return ans

    def endpoint(self,im,j,t):
        pix=pixel_digest([im])[0]
        k=digest([identity(),j,t,pix,self.ver])
        f=N/SB/'inversion'/str(self.ver)/t/f'{j:04d}.npz'
        with exclusive(f):
            if not f.exists():
                # The public empty-prompt inversion has no key, ID hypothesis or caption.
                self.torch.manual_seed(int(hash_bytes(f'published-inversion/{self.ver}/{j}/{t}'.encode())[:15],16))
                start=time.monotonic()
                out=self.inv.exact_inversion(im,prompt='',guidance_scale=3.,num_inference_steps=50,
                       solver_order=1,test_num_inference_steps=50,inv_order=0,decoder_inv=True,model_id=self.name,pipe=self.pipe)
                z=out.detach().float().cpu().numpy()[0]
                assert z.shape==(4,64,64) and np.isfinite(z).all()
                save(f,identity=k,x=z,seconds=time.monotonic()-start)
            with np.load(f,allow_pickle=False) as a:
                assert str(a['identity'])==k
                z,dt=a['x'],float(a['seconds'])
                assert z.shape==(4,64,64) and z.dtype==np.float32 and np.isfinite(z).all()
        return z,dt

def clean_rewrite(b,j):
    r=row(j)
    t='i2p21' if b.ver==21 else 'i2p15'
    if b.ver==21 and not path(SB,j,'clean').exists():
        b.torch.manual_seed(r['seed'])
        y=b.adapter.issue([r['text']],key_for(SB,r),[r['seed']],[r['issue']])[0]
        save_rgb(SB,j,'clean',y)
    im,_=fetch(SB,j,'clean')
    z,dt=b.endpoint(im,j,'clean')
    if not path(SB,j,t).exists():
        a=b.generate([wanted(j)['text']],[z])[0]
        assert pixel_digest([a])!=pixel_digest([im])
        save_rgb(SB,j,t,a,attack_inversion=hash_bytes(z.tobytes()))
    x,u=fetch(SB,j,t)
    assert str(u['attack_inversion'])==hash_bytes(z.tobytes())
    return dt

def score(b,i,t):
    assert b.ver==21
    obs=[]
    for j in range(i,i+4):
        r=row(j)
        im,a=fetch(SB,j,t)
        z,dt=b.endpoint(im,j,t)
        result=b.adapter.score([im],[{50:z}],[key_for(SB,r)])[0]
        label=regular(SB,result)
        assert (label=='W')==(result['index_hat'] is not None and result['matches']>=167)
        obs.append(dict(position=j,task=t,query_hash=a['query'],label=label,same_id=int(result['index_hat']==r['issue']),
             score=result['matches'],candidate=int(result['index_hat'] is not None),
             verify_s=dt,endpoint_hash=hash_bytes(z.tobytes())))
        print('SemBind verify',j,t,label,round(dt,1),flush=True)
    return obs

def stage(what,starts):
    start=time.monotonic()
    b=Author(15 if what=='make15' else 21)
    for i in starts:
        if score_path(SB,i).exists():
            verify_scores(SB,i);continue
        if what in ('make21','make15'):
            for j in range(i,i+4):
                dt=clean_rewrite(b,j)
                print('SemBind',what,j,round(dt,1),round(time.monotonic()-start,2),flush=True)
            if what=='make21':
                # Hold a complete pair of readings before the 1.5 pass.
                for t in ('clean','i2p21'):
                    f=N/SB/'prior'/t/f'{i:04d}.json.gz'
                    with exclusive(f):
                        if not f.exists():save_once(f,dict(protocol=identity(),rows=score(b,i,t)))
        elif what=='read':
            with exclusive(score_path(SB,i)):
                records=[]
                for t in PUBLIC:
                    f=N/SB/'prior'/t/f'{i:04d}.json.gz'
                    if f.exists():
                        a=load(f)
                        assert a['protocol']==identity()
                        records.extend(a['rows'])
                    else:
                        records.extend(score(b,i,t))
                record(SB,i,records)
        else:raise KeyError(what)
    print('complete SemBind',what,len(starts)*4,round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('actions',nargs='+',choices=['make21','make15','read'])
    parser.add_argument('--first',type=int,default=0);parser.add_argument('--stop',type=int,default=50)
    parser.add_argument('--wait',type=int,default=21600)
    a=parser.parse_args()
    os.umask(0o077)
    print('published',identity(),flush=True)
    assert 0<=a.first<a.stop<=50
    engine.ready(a.wait)
    import torch
    for x in a.actions:
        stage(x,BLOCKSTRIDE[a.first:a.stop])
        gc.collect()
        torch.cuda.empty_cache()
