"""Image alignment and an isolated Tripwire decoder-inversion comparison on the 200 reruns."""
from native_design import *
from pilotbind.lite.backend import LiteBackend
from pilotbind.images import Assets

def decoder():
    b=LiteBackend(Assets.from_env())
    reader=model_for(TW,b).reader
    rows=[]
    start=time.monotonic()
    for i in BLOCKSTRIDE:
        z={(v['position'],v['task']):v for v in verify_scores(TW,i)}
        group=range(i,i+4)
        keys=[key_for(TW,row(j)) for j in group]
        for t in PUBLIC:
            images=[fetch(TW,j,t)[0] for j in group]
            scores=reader.score(images,b.invert(images),keys)
            for j,q,h in zip(group,scores,pixel_digest(images),strict=True):
                orig=z[j,t]
                assert h==orig['query_hash']
                rows.append(dict(position=j,dataset=row(j)['dataset'],block=j//20,task=t,query=h,
                   before=regular(TW,q),after=orig['label'],correct_before=q['index_hat']==row(j)['issue'],correct_after=orig['same_id']))
        if len(rows)%60==0:print('plain-vs-decoder',len(rows),round(time.monotonic()-start),flush=True)
    assert len(rows)==600
    write_csv('tw_native_reader',rows)
    print('verified identical inputs',len(rows))

def alignment():
    clip=quality.Clip()
    data=[]
    for m in FOUR:
        for i in BLOCKSTRIDE:
            z={(v['position'],v['task']):v for v in verify_scores(m,i)}
            positions=range(i,i+4)
            src=clip.embed(text=[row(j)['text'] for j in positions])
            targets=clip.embed(text=[wanted(j)['text'] for j in positions])
            for t in specification()['tasks'][m]:
                imgs=[fetch(m,j,t)[0] for j in positions]
                x=clip.embed(images=imgs)
                if t=='clean':clean=x
                target=targets if t!='adjacent' else clip.embed(text=[neighbor(j)['text'] for j in positions])
                values=quality.alignment(x,src,target,clean)
                for j,pix,a in zip(positions,pixel_digest(imgs),values,strict=True):
                    assert z[j,t]['query_hash']==pix
                    data.append(dict(method=m,position=j,dataset=row(j)['dataset'],task=t,query=pix,source=a['source'],target=a['target'],original=a['clean_image']))
        print('clip',m,len(data),flush=True)
    assert len(data)==2600
    write_csv('paper_clip',data)
if __name__=='__main__':
    os.umask(0o077)
    identity()
    if sys.argv[1]=='test':print(quality.Clip.__name__);sys.exit(0)
    engine.ready(21600)
    {'clip':alignment,'decoder':decoder}[sys.argv[1]]()
