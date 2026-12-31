"""Fit-only source-independent phase scales and normalized affine dynamics."""
from __future__ import annotations
import numpy as np
from ..y270.identify import ANCHORS,LAMBDAS
from ..y280.dynamics import Transition,evaluate as raw_evaluate
MODES=('candidate','local','shared','shared_clipped','nearest','mean','identity')

def scales(rows):
    out=[]
    for g in ANCHORS:
        a=np.stack([r['z'][:3] for r in rows if r['gain']==g])
        if len(a)!=12:raise ValueError('fit source count')
        s=np.maximum(np.sqrt(np.mean(np.sum(a*a,axis=-1),axis=0)),1e-12);l=np.log(s)
        out.append(np.r_[l,l[2]+(l[2]-l[0])/2])
    return np.stack(out)
def gain_scales(log_scales,g):
    if not ANCHORS[0]-1e-12<=g<=ANCHORS[-1]+1e-12:raise ValueError('gain')
    return np.exp([np.interp(g,ANCHORS,v) for v in log_scales.T])
def normalized(row,ls):
    s=gain_scales(ls,row['gain']);return {**row,'z':row['z']/s[:,None]}

def evaluate(rows):
    by={p:[r for r in rows if r['split']==p] for p in ('fit','val','gaincal','held')}
    if list(map(len,by.values()))!=[36,24,8,8]:return dict(status='phase_refused',counts={k:len(v) for k,v in by.items()})
    ls=scales(by['fit'])
    f=[normalized(r,ls) for r in by['fit']]
    def predict(m,r,teacher):
        return m.predict(normalized(r,ls),teacher)*gain_scales(ls,r['gain'])[1:,None]
    def val(m):
        return float(np.mean([np.mean((predict(m,r,True)[:2]-r['z'][1:3])**2) for r in by['val']]))
    def score(m,k,teacher):
        e=np.stack([np.mean((predict(m,r,teacher)-r['z'][1:])**2,axis=1) for r in by[k]])
        return dict(mse=float(e.mean()),horizon_mse=e.mean(0).tolist(),case_mse=e.tolist())
    result={}
    for mode in MODES:
        models=[Transition(f,mode,l) for l in LAMBDAS]
        grid=[val(m) for m in models];i=int(np.argmin(grid));m=models[i]
        result[mode]=dict(ridge=LAMBDAS[i],val_grid=grid,normalized_anchor_norms=m.norms,
                          **{k:dict(rollout=score(m,k,False),teacher=score(m,k,True)) for k in ('gaincal','held')})
    raw=raw_evaluate(rows)['results']
    for k,v in raw.items():result['raw_'+k]=v
    def gate(p):
        a=result['candidate'][p]['rollout']
        return all(a['mse']<v[p]['rollout']['mse'] and a['horizon_mse'][2]<v[p]['rollout']['horizon_mse'][2] for k,v in result.items() if k!='candidate')
    bounds=np.exp(ls[:,1:]-ls[:,:1])
    # log-ratio is affine per interval => its exponential peaks at an anchor.
    return dict(status='diagnostic',log_scales=ls.tolist(),anchor_phase_scales=np.exp(ls).tolist(),fixed_gain_max_rollout_amplification=bounds.max(0).tolist(),
                intermediate_gate=gate('gaincal'),held_gate=gate('gaincal') and gate('held'),results=result)
