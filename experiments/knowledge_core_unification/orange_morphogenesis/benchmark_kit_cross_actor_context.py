"""M213 genuine cross-actor context transfer of same natural caption.
FIT observed sources only, CAL choose mix and confidence; HELD new actual
actor/clip and measured first .5s, held suffix effect audit. No exact
source-identity claim for an inferred context-conditioned effect.
"""
import argparse,json,collections
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,encode
from .benchmark_kit_local_effect_charts import pre
from .benchmark_kit_signed_operators import effect
from .benchmark_scope_operator import Native
from .local_dendritic_intervention import unit

def suffix(r):
    t=r['time']-r['time'][0];ix=np.flatnonzero(t>=.5)
    if len(ix)<8:return None
    d=dict(r,position=r['position'][ix],rotation=r['rotation'][ix])
    return effect(d)
def run(seed,rs,cache):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));nf=int(.6*len(groups));nc=int(.2*len(groups));sets=[set(groups[:nf]),set(groups[nf:nf+nc]),set(groups[nf+nc:])]
    split={k:[i for i,r in enumerate(rs) if r['group'] in g] for k,g in zip(('fit','cal','held'),sets)}
    fi,ca,he=(split[k] for k in ('fit','cal','held'));p0=np.stack([r['p0'] for r in rs]);p1=np.stack([r['p1'] for r in rs]);Y=np.stack([r['suffix'] for r in rs])
    mu=p0[fi].mean(0);sd=np.maximum(p0[fi].std(0),.05);ys=np.maximum(Y[fi].std(0),[.35,.35,np.pi/4]);Y=Y/ys
    R=rng.choice((-1.,1.),size=(512,p0.shape[1]))/np.sqrt(p0.shape[1]);cx=np.stack([unit(R@((r-mu)/sd)) for r in p0]);cy=np.stack([unit(R@((r-mu)/sd)) for r in p1])
    sources=collections.defaultdict(list)
    for i in fi:
        for q in rs[i]['captions']:
            if q in cache:sources[q].append(i)
    def candidates(indices):return [(i,q,sources[q]) for i in indices for q in rs[i]['captions'] if q in sources]
    B=candidates(ca);C=candidates(he)
    def predict(i,ids,beta):
        v=cx[ids]@cy[i];mean=Y[ids].mean(0)
        if beta==0:return mean,float(max(v))
        w=np.exp(beta*(v-max(v)));w/=w.sum();return w@Y[ids],float(max(v))
    def mse(rows,beta):return np.mean([np.mean((predict(i,ids,beta)[0]-Y[i])**2) for i,q,ids in rows]) if rows else None
    # Degree>=2 exact same cue but context-dependent alternatives. Only
    # independent CAL pairs with such ambiguity can choose weighting.
    cal_multi=[z for z in B if len(z[2])>=2];held_multi=[z for z in C if len(z[2])>=2]
    betas=(0.,1.,3.,8.,20.)
    chosen=min(betas,key=lambda b:(mse(cal_multi,b),b)) if len(cal_multi)>=3 else 0.
    # Optional activation threshold CAL: each active query should improve
    # over text mean (or tie); if no gain evidence, leave beta zero.
    cut=1.1;support=[]
    if chosen:
        opts=[]
        for t in (0.,.2,.4,.6,.8):
            active=[(i,q,ids) for i,q,ids in cal_multi if predict(i,ids,chosen)[1]>=t]
            if len(active)<2:continue
            base=mse(active,0.);ctx=mse(active,chosen)
            if ctx<=.98*base:opts.append((len(active),-ctx,t))
        if opts:_,_,cut=max(opts)
    def score(data):
        out=dict(n=len(data),multi=sum(len(ids)>=2 for i,q,ids in data),active=0,improved=0,hurt=0);base=[];soft=[];gated=[];wrong=[]
        # Per-query wrong early-context actor permutation only; same cue
        # and observed source set. Actual source field means fixed.
        if data:
            ix=list(range(len(data)));perm=dict(zip(ix,ix[1:]+ix[:1]))
        for j,(i,q,ids) in enumerate(data):
            z,sim=predict(i,ids,chosen);b,_=predict(i,ids,0.)
            # Context-swapped independent query geometry, not an actual
            # external observation: negative control only.
            widx=data[perm[j]][0];zz,_=predict(widx,ids,chosen)
            valid=len(ids)>=2 and chosen>0 and sim>=cut;g=z if valid else b
            a=float(np.mean((b-Y[i])**2));e=float(np.mean((g-Y[i])**2));base.append(a);soft.append(float(np.mean((z-Y[i])**2)));gated.append(e);wrong.append(float(np.mean(((zz if valid else b)-Y[i])**2)))
            out['active']+=int(valid);out['improved']+=int(e<a-1e-10);out['hurt']+=int(e>a+1e-10)
        out.update(text_mse=float(np.mean(base)) if base else None,context_mse=float(np.mean(soft)) if soft else None,gated_mse=float(np.mean(gated)) if gated else None,wrong_context_mse=float(np.mean(wrong)) if wrong else None)
        return out
    return dict(seed=seed,fit_motions=len(fi),cal_motions=len(ca),held_motions=len(he),cal_repeat=len(B),cal_multi=len(cal_multi),beta=chosen,cut=cut,held=score(C),held_multi=score(held_multi))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);r2=[]
    for r in rs:
        z,w=pre(r,0),pre(r,1);y=suffix(r)
        if z is not None and w is not None and y is not None:r2.append(dict(r,p0=z,p1=w,suffix=y))
    native=Native(a.assets,186101);cache=encode(native,r2,186101);panels=[]
    for seed in range(213101,213221,10):
        v=run(seed,r2,cache);panels.append(v);print(seed,v['cal_multi'],v['beta'],v['held_multi'],flush=True)
    a.out.write_text(json.dumps(dict(scope='true cross-actor identical natural caption transfer, measured first .5s context only, held suffix signed effect, CAL chooses text/context weighting, no exact source identity',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
