"""Matched edits from SemBind Tables 5 and 6 and the benchmark's five standard distortions."""
from native_design import *
from experiments.sd21.protocol import transforms
from PIL import ImageEnhance
from pilotbind.images import Assets
from pilotbind.lite.backend import LiteBackend
from pilotbind.recovery.inversion import Inverter

ED=tuple(BENIGN[1:])
assert ED==('jpeg70','blur3','noise001','median7','resize05')
EDITROOT=N/'edits'
def spec():
    return dict(parent=identity(),tasks=list(ED),methods=list(FOUR),
           adjustment='Published SemBind brightness factor exactly 1.0. Assert unchanged RGB and use the same clean decision; exclude it from the common five distortions.',
           generators='The original 200 rerun images and frozen readers. Apply each edit independently, once, using the existing benchmark implementation.',
           comparisons='Compare SemBind with Tables 5 and 6 per edit. Tripwire single-network variant, ordinary SEAL and PilotBind are additional common conditions. No substitution of a main-encoder or exhaustive-search row.')
def register():
    save_once(EDITROOT/'design.json',spec())
    print(digest(spec()))
def loc(m,i,t):
    return EDITROOT/m/t/f'{i:04d}.json.gz'
def material(m,i):
    v=[fetch(m,j,'clean')[0] for j in range(i,i+4)]
    a=[ImageEnhance.Brightness(x).enhance(1.) for x in v]
    assert pixel_digest(a)==pixel_digest(v)
    return v
def edited(v,i,t):
    assert t in ED
    a=[transforms(x,t,f"paired/{row(i+k)['seed']}/{t}") for k,x in enumerate(v)]
    assert all(x!=y for x,y in zip(pixel_digest(a),pixel_digest(v),strict=True))
    return a
def load_edit(m,i,t,src,target):
    rec=load(loc(m,i,t))
    assert rec['checksum']==digest({k:v for k,v in rec.items() if k!='checksum'})
    assert rec['protocol']==digest(spec())
    q=rec['rows']
    assert all(v['method']==m and v['task']==t and v['position']==i+h for h,v in enumerate(q))
    assert pixel_digest(src)==[r['source_query'] for r in q]
    assert pixel_digest(target)==[r['query'] for r in q]
    return q
def run(m,idx):
    if m==SB:
        from native_sem import Author
        b=Author(21)
    elif m==SL:
        from native_seal import Official
        b=Official()
    else:
        b=LiteBackend(Assets.from_env())
        adapter=model_for(m,b)
        if m==TW:inv=Inverter(b)
    u=time.monotonic()
    for i in idx:
        v=material(m,i)
        keys=[key_for(m,row(j)) for j in range(i,i+4)]
        for t in ED:
            a=edited(v,i,t)
            with exclusive(loc(m,i,t)):
                if not loc(m,i,t).exists():
                    if m==SB:
                        q=[]
                        for j,im,k in zip(range(i,i+4),a,keys,strict=True):
                            z,dt=b.endpoint(im,j,t)
                            q.extend(b.adapter.score([im],[{50:z}],[k]))
                    elif m==SL:
                        q=[]
                        for im in a:
                            z=b.invert(im);ref=b.reference(im)
                            ds=b.dist(z,ref,1024)
                            assert len(ds)==1024
                            q.append(dict(matches=int(np.sum(np.asarray(ds)<2.3))))
                    elif m==TW:
                        tr=[x for h in (0,2) for x in inv.invert(a[h:h+2],100)]
                        q=adapter.reader.score(a,tr,keys)
                    elif m==T:
                        _,q=adapter.read(a,keys)
                    records=[]
                    for j,k,r,y in zip(range(i,i+4),pixel_digest(v),q,pixel_digest(a),strict=True):
                        pred=regular(m,r)
                        records.append(dict(method=m,position=j,task=t,dataset=row(j)['dataset'],block=j//20,source_query=k,query=y,
                                      label=pred,score=scalar(m,r),id_ok=int(r.get('index_hat')==row(j)['issue']) if m!=SL else ''))
                    payload=dict(protocol=digest(spec()),rows=records)
                    save_once(loc(m,i,t),dict(**payload,checksum=digest(payload)))
                got=load_edit(m,i,t,v,a)
                print('edits',m,i,t,''.join(x['label'] for x in got),round(time.monotonic()-u,1),flush=True)
    print('complete edits',m,len(idx)*4,round(time.monotonic()-u,1),flush=True)
def export(methods,ix):
    records=[]
    for m in methods:
        for i in ix:
            v=material(m,i)
            for t in ED:records.extend(load_edit(m,i,t,v,edited(v,i,t)))
        print('verified',m,len(ix)*20,flush=True)
    assert len(records)==len(methods)*len(ix)*20
    assert len(set(r['query'] for r in records))==len(records)
    assert tuple(ix)==BLOCKSTRIDE
    if set(methods)==set(FOUR):write_csv('paper_edits',records)
    for m in methods:write_csv('paper_edits_'+m,[r for r in records if r['method']==m])
if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['register','run','report'])
    p.add_argument('methods',nargs='*')
    p.add_argument('--first',type=int,default=0);p.add_argument('--stop',type=int,default=50)
    a=p.parse_args()
    if a.action=='register':register()
    else:
        assert load(EDITROOT/'design.json')==spec()
        assert set(a.methods)<=set(FOUR) and len(set(a.methods))==len(a.methods)
        idx=BLOCKSTRIDE[a.first:a.stop]
        assert idx
        if a.action=='run':
            m,=a.methods
            for i in idx:material(m,i)
            engine.ready(21600)
            run(m,idx)
        if a.action=='report':export(a.methods or FOUR,idx)
