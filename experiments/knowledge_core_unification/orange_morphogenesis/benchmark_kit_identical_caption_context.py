"""M205 identical real human caption over distinct physical clips:
measured early context versus cue-only ambiguity. Diagnostic contrasting
pairs selected on observed effects, not a population prediction estimate.
Fit even prefix frames, query odd measured prefix frames; no after raw.
"""
import argparse,json,collections
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode
from .benchmark_kit_signed_operators import effect
from .benchmark_kit_local_effect_charts import pre
from .benchmark_scope_operator import Native
from .local_dendritic_intervention import unit
def run(rs,cache,seed):
    forms=collections.defaultdict(list)
    for i,r in enumerate(rs):
        for q in r['captions']:
            if q in cache:forms[q].append(i)
    p0=np.stack([r['p0'] for r in rs]);p1=np.stack([r['p1'] for r in rs]);Y=np.stack([effect(r) for r in rs]);rng=np.random.default_rng(seed)
    P=rng.choice((-1.,1.),size=(512,p0.shape[1]))/np.sqrt(p0.shape[1]);C=rng.choice((-1.,1.),size=(512,64))/8
    results=[];total_pairs=0
    for q,ids in forms.items():
        for k,i in enumerate(ids):
            for j in ids[:k]:
                if rs[i]['group']==rs[j]['group']:continue
                total_pairs+=1;raw_delta=Y[i]-Y[j]
                if not np.any(abs(raw_delta)>=np.array([.35,.35,np.pi/4])):continue
                # Normalize physical coordinates only on other actors, never
                # on either contrast participant or their outcomes.
                old=[v for v,r in enumerate(rs) if r['group'] not in (rs[i]['group'],rs[j]['group'])]
                if len(old)<8:continue
                mu=p0[old].mean(0);sd=np.maximum(p0[old].std(0),.05);ys=np.maximum(Y[old].std(0),[.35,.35,np.pi/4]);target=Y[[i,j]]/ys
                h=unit(C@unit(cache[q]['native64']));ctx0=np.stack([unit(P@((p0[v]-mu)/sd)) for v in (i,j)]);ctx1=np.stack([unit(P@((p1[v]-mu)/sd)) for v in (i,j)])
                hsign=np.where(h>=0,1.,-1.)
                keys={'cue_only':(np.stack((h,h)),np.stack((h,h))), 'physical_only':(ctx0,ctx1), 'bound':(ctx0*hsign,ctx1*hsign),'concat':(np.concatenate((np.stack((h,h)),ctx0),axis=1)/np.sqrt(2.),np.concatenate((np.stack((h,h)),ctx1),axis=1)/np.sqrt(2.))}
                r={}
                for m,(x,z) in keys.items():
                    W=x.T@np.linalg.solve(x@x.T+.1*np.eye(2),target);pred=z@W
                    # Exact source association audit, compare distance to
                    # distinct observed targets, not semantic label.
                    nearest=np.argmin(np.sum((pred[:,None,:]-target[None,:,:])**2,axis=2),axis=1)
                    swapped=pred[::-1];delta=pred[0]-pred[1];t=target[0]-target[1]
                    reverse=np.linalg.norm(delta)>1e-12 and float(delta@t)<0
                    r[m]=dict(mse=float(np.mean((pred-target)**2)),context_swap_mse=float(np.mean((swapped-target)**2)),correct_route=int(np.sum(nearest==np.arange(2))),direction_correct=bool(float(delta@t)>1e-9),direction_reversed=bool(reverse),key_cos=float(x[0]@x[1]),pred_delta=float(np.linalg.norm(delta)),target_delta=float(np.linalg.norm(t)))
                results.append(dict(effect_contrast=True,metrics=r))
    return dict(seed=seed,total_cross_subject_exact_caption_pairs=total_pairs,contrasts=len(results),results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);r2=[]
    for r in rs:
        z,w=pre(r,0),pre(r,1)
        if z is not None and w is not None:r2.append(dict(r,p0=z,p1=w))
    native=Native(a.assets,186101);cache=encode(native,r2,186101);panels=[]
    for seed in (205101,205111,205121):
        v=run(r2,cache,seed);panels.append(v);print(seed,v['total_cross_subject_exact_caption_pairs'],v['contrasts'],{m:sum(r['metrics'][m]['direction_correct'] for r in v['results']) for m in ('cue_only','physical_only','bound','concat')},flush=True)
    a.out.write_text(json.dumps(dict(scope='diagnostic actual identical human captions across different subjects and contrasting observed signed effects; actual early context only, two observed source pairs, alternate interleaved before samples, no generalization claim',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
