"""M206 complementary cue and physical context on actual KIT contrasts:
different actor, similar measured early pose, materially different signed
effect. First real description observed, alternate real description held.
Diagnostic selected contrasts, no general-population accuracy claim.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode
from .benchmark_kit_signed_operators import effect
from .benchmark_kit_local_effect_charts import pre
from .benchmark_scope_operator import Native
from .local_dendritic_intervention import unit
def run(rs,cache,seed):
    p0=np.stack([r['p0'] for r in rs]);p1=np.stack([r['p1'] for r in rs]);Y=np.stack([effect(r) for r in rs]);rng=np.random.default_rng(seed)
    P=rng.choice((-1.,1.),size=(512,p0.shape[1]))/np.sqrt(p0.shape[1]);C=rng.choice((-1.,1.),size=(512,64))/8
    groups=sorted({r['group'] for r in rs});rng.shuffle(groups);fit=set(groups[:max(1,len(groups)//2)])
    fi=[i for i,r in enumerate(rs) if r['group'] in fit];hi=[i for i,r in enumerate(rs) if r['group'] not in fit and len([q for q in r['captions'] if q in cache])>=2]
    mu=p0[fi].mean(0);sd=np.maximum(p0[fi].std(0),.05);ys=np.maximum(Y[fi].std(0),[.35,.35,np.pi/4])
    ctx0=np.stack([unit(P@((v-mu)/sd)) for v in p0]);ctx1=np.stack([unit(P@((v-mu)/sd)) for v in p1])
    caps={i:[q for q in r['captions'] if q in cache] for i,r in enumerate(rs)}
    contrasts=[]
    for ix,i in enumerate(hi):
        for j in hi[:ix]:
            if rs[i]['group']==rs[j]['group'] or caps[i][0]==caps[j][0]:continue
            if not np.any(abs(Y[i]-Y[j])>=np.array([.35,.35,np.pi/4])):continue
            sim=float(ctx0[i]@ctx0[j]);contrasts.append((sim,i,j))
    # Fix pair budget by before-context similarity only; measured effect
    # difference defines diagnostic contrast set, never enters query.
    contrasts.sort(reverse=True);selected=[];used=set()
    for sim,i,j in contrasts:
        if i in used or j in used:continue
        selected.append((sim,i,j));used.update((i,j))
        if len(selected)>=20:break
    results=[]
    def cue(q):return unit(C@unit(cache[q]['native64']))
    for sim,i,j in selected:
        target=Y[[i,j]]/ys;h=np.stack([cue(caps[i][0]),cue(caps[j][0])]);h2=np.stack([cue(caps[i][1]),cue(caps[j][1])])
        x=ctx0[[i,j]];z=ctx1[[i,j]]
        def bind(a,b):return np.stack([u*np.where(v>=0,1.,-1.) for u,v in zip(a,b)])
        keys={
            'physical':(x,z,z),
            'cue':(h,h,h2),
            'bound':(bind(h,x),bind(h,z),bind(h2,z)),
            'concat':(np.c_[h,x]/np.sqrt(2.),np.c_[h,z]/np.sqrt(2.),np.c_[h2,z]/np.sqrt(2.))}
        r={}
        for m,(A,B,D) in keys.items():
            W=A.T@np.linalg.solve(A@A.T+.1*np.eye(2),target)
            known=B@W;alt=D@W
            def metrics(v):
                nearest=np.argmin(np.sum((v[:,None,:]-target[None,:,:])**2,axis=2),axis=1);delta=v[0]-v[1];t=target[0]-target[1]
                return dict(mse=float(np.mean((v-target)**2)),correct_route=int(np.sum(nearest==np.arange(2))),direction_correct=bool(float(delta@t)>1e-9))
            r[m]=dict(observed=metrics(known),alternate=metrics(alt))
        results.append(dict(prefix_similarity=sim,metrics=r))
    return dict(seed=seed,candidate_pairs=len(contrasts),qualified=len(results),results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);r2=[]
    for r in rs:
        z,w=pre(r,0),pre(r,1)
        if z is not None and w is not None:r2.append(dict(r,p0=z,p1=w))
    native=Native(a.assets,186101);cache=encode(native,r2,186101);panels=[]
    for seed in (206101,206111,206121,206131,206141,206151):
        v=run(r2,cache,seed);panels.append(v);print(seed,v['qualified'],{m:sum(r['metrics'][m]['alternate']['direction_correct'] for r in v['results']) for m in ('physical','cue','bound','concat')},flush=True)
    a.out.write_text(json.dumps(dict(scope='diagnostic actual separate-subject clips with similar measured early pose and distinct signed effect; first real caption observed, alternate real caption not trained, no semantic or real command claim',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
