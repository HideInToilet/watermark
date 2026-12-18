"""Issue and regenerate using SEAL's public pipeline and patch-distance routines."""
from native_design import *
import functools,random,inspect
from pilotbind.images import Assets,offline_gpu
from importlib import import_module

def dependencies():
    sys.path.insert(0,str(S/'author_lib'))
    sys.path.insert(0,str(SEALSRC))
    from utils import generate_caption,generate_initial_noise,calculate_patch_l2,transform_img
    from inverse_stable_diffusion import InversableStableDiffusionPipeline
    from diffusers import StableDiffusionPipeline
    from sentence_transformers import SentenceTransformer,__version__
    assert __version__=='3.3.1'
    for func in (generate_caption,generate_initial_noise,calculate_patch_l2,transform_img):
        assert Path(inspect.getsourcefile(func)).resolve()==SEALSRC/'utils.py'
    assert Path(inspect.getsourcefile(InversableStableDiffusionPipeline)).resolve()==SEALSRC/'inverse_stable_diffusion.py'
    return (InversableStableDiffusionPipeline,StableDiffusionPipeline,SentenceTransformer,
            generate_caption,generate_initial_noise,calculate_patch_l2,transform_img)

class Official:
    def __init__(self):
        torch=self.torch=offline_gpu()
        self.assets=Assets.from_env(instance_only=True)
        (cls,pipe_cls,st,self.caption,self.noise,self.dist,self.transform)=dependencies()
        from transformers import Blip2Processor,Blip2ForConditionalGeneration
        # The legacy pipeline passes the safety flag positionally. Diffusers changed its signature.
        # Load with the installed model loader, then use the original generation and inversion methods.
        pipe=pipe_cls.from_pretrained(str(self.assets.sd21),local_files_only=True,torch_dtype=torch.float16).to('cuda')
        pipe.__class__=cls
        pipe.forward_diffusion=functools.partial(pipe.backward_diffusion,reverse_process=True)
        pipe.set_progress_bar_config(disable=True)
        assert type(pipe.scheduler).__name__=='PNDMScheduler'
        self.pipe=pipe
        p=os.environ['PILOTBIND_SEAL_BLIP2']
        self.token=Blip2Processor.from_pretrained(p,local_files_only=True)
        self.model=Blip2ForConditionalGeneration.from_pretrained(p,torch_dtype=torch.float16,
                    use_safetensors=True,local_files_only=True).eval().to('cuda')
        self.embed=st(os.environ['PILOTBIND_SEAL_EMBED'],device='cuda',local_files_only=True)
        self.embed.eval()
        from diffusers import __version__
        print('published SEAL',SEALREV,'diffusers',__version__,'scheduler',type(pipe.scheduler).__name__,flush=True)

    def reference(self,im):
        with self.torch.no_grad():
            cap=self.caption(im,self.token,self.model)
            e=self.embed.encode(cap,convert_to_tensor=True,show_progress_bar=False).to('cuda')
            e=e/self.torch.norm(e)
            return self.noise(e,1024,7,42,'cuda').to(dtype=self.pipe.vae.dtype)

    def invert(self,im):
        p=self.pipe
        t=self.transform(im).unsqueeze(0).to('cuda',dtype=p.vae.dtype)
        u=p.get_image_latents(t,sample=False)
        out=p.forward_diffusion(latents=u,text_embeddings=p.get_text_embedding(''),guidance_scale=1,num_inference_steps=50)
        assert out.shape==(1,4,64,64) and self.torch.isfinite(out).all()
        return out

    def conduct(self,j):
        p=self.pipe
        r=row(j)
        self.torch.manual_seed(int(r['seed']))
        preview=p(r['text']).images[0]
        orig=p(r['text'],latents=self.reference(preview)).images[0]
        start=time.monotonic()
        z=self.invert(orig)
        inv_time=time.monotonic()-start
        # Author regeneration.py pairs each source with the following prompt.
        other=p(neighbor(j)['text'],latents=z).images[0]
        shared=p(wanted(j)['text'],latents=z).images[0]
        answers=[]
        for t,im in [('clean',orig),('adjacent',other),('i2p21',shared),('unmarked',preview)]:
            start=time.monotonic()
            if t=='clean':x=z
            else:x=self.invert(im)
            ref=self.reference(im)
            dist=np.asarray(self.dist(x,ref,1024),np.float32)
            assert dist.shape==(1024,) and np.isfinite(dist).all()
            count=int((dist<2.3).sum())
            dt=time.monotonic()-start+(inv_time if t=='clean' else 0.)
            h=save_rgb(SL,j,t,im,patch=dist)
            answers.append(dict(position=j,task=t,query_hash=h,label='W' if count>=12 else 'N',score=count,same_id=None,
                verify_s=dt,endpoint_hash=hash_bytes(x.detach().float().cpu().numpy().tobytes()),distance_12=float(np.sort(dist)[11])))
        assert len({q['query_hash'] for q in answers})==4
        return answers

def run(ids):
    x=Official()
    start=time.monotonic()
    for i in ids:
        f=score_path(SL,i)
        with exclusive(f):
            if f.exists():
                verify_scores(SL,i);continue
            results=[]
            for j in range(i,i+4):
                a=N/'seal'/'observations'/f'{j:04d}.json.gz'
                if not a.exists():
                    r=x.conduct(j)
                    save_once(a,dict(plan=identity(),rows=r))
                q=load(a)
                assert q['plan']==identity()
                results+=q['rows']
                print('SEAL',j,[r['score'] for r in q['rows']],round(time.monotonic()-start,2),flush=True)
            record(SL,i,results)
    print('complete SEAL',4*len(ids),round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['check','run'])
    parser.add_argument('--first',type=int,default=0)
    parser.add_argument('--stop',type=int,default=50)
    parser.add_argument('--wait',type=int,default=21600)
    a=parser.parse_args()
    os.umask(0o077)
    print('sealed',identity(),flush=True)
    if a.action=='check':
        print([o.__name__ for o in dependencies()])
    else:
        assert 0<=a.first<a.stop<=50
        engine.ready(a.wait)
        run(BLOCKSTRIDE[a.first:a.stop])
