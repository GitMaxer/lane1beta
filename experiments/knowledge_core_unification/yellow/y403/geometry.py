"""Training-only maximin temporal geometry on fixed physical observations.
No host ticks, no learned synapses, no held-dependent phase selection.
"""
from __future__ import annotations
from itertools import combinations
import numpy as np
from scipy.optimize import linprog

def normalized(frames):
    z=np.asarray(frames,dtype=np.float64)
    if z.ndim!=2 or len(z)!=8 or not np.isfinite(z).all():raise ValueError('frame shape/values')
    n=np.linalg.norm(z,axis=1);good=n>1e-12
    out=np.zeros_like(z);out[good]=z[good]/n[good,None]
    return out,good

def plan(prototypes):
    """Maximise minimum pairwise cosine distance on phases present for every fit source."""
    if len(prototypes)<2:raise ValueError('too few fit sources')
    values=[normalized(v) for v in prototypes.values()]
    if len({v.shape for v,g in values})!=1:raise ValueError('incompatible frames')
    eligible=np.all([g for v,g in values],axis=0);n=int(eligible.sum());uniform=eligible.astype(float)/n if n else np.zeros(8)
    if n<2:return uniform,dict(eligible=eligible.tolist(),reason='fewer than two shared fit phases')
    pair=np.array([1-np.sum(v*w,axis=1) for (v,g),(w,h) in combinations(values,2)])
    # No more than half of total weight on one time bin. Use a fixed balanced
    # schedule when no strictly stronger geometric lower bound is certified.
    constraints=np.c_[-pair,np.ones(len(pair))]
    bounds=[(0,.5) if x else (0,0) for x in eligible]+[(0,2)]
    result=linprog(np.r_[np.zeros(8),-1.],A_ub=constraints,b_ub=np.zeros(len(pair)),A_eq=np.r_[np.ones(8),0.][None,:],b_eq=[1.],bounds=bounds,method='highs')
    if not result.success:raise RuntimeError('phase geometry optimization failed')
    w=np.maximum(result.x[:8],0.)
    if abs(w.sum()-1)>1e-9 or np.any(w[~eligible]>1e-10) or w.max()>.5+1e-9:raise RuntimeError('invalid phase geometry')
    baseline=float((pair@uniform).min());minimum=float((pair@w).min())
    if minimum+1e-9<baseline or abs(minimum-result.x[-1])>1e-8:raise RuntimeError('invalid maximin certificate')
    return (w if minimum>baseline+1e-9 else uniform),dict(eligible=eligible.tolist(),uniform_margin=baseline,maximin_margin=minimum,reason='fit-only pairwise separation')

def identify(query,prototypes,weights):
    q,alive=normalized(query);weights=np.asarray(weights,dtype=float)
    if weights.shape!=(8,) or np.any(weights<0) or not np.isfinite(weights).all():raise ValueError('phase weights')
    use=weights*alive
    if use.sum()<=1e-12:return None
    scores=[]
    for key,frames in prototypes.items():
        p,g=normalized(frames)
        if p.shape!=q.shape:raise ValueError('candidate shape')
        # A missing prototype cannot help a candidate at a selected phase.
        if np.any((use>0)&~g):continue
        scores.append((float(use@np.sum(q*p,axis=1)),key))
    scores.sort(reverse=True)
    return scores[0][1] if len(scores)>=2 and scores[0][0]-scores[1][0]>1e-12 else None
