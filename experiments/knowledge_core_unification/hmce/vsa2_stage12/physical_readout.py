"""Separate threshold-calibration and policy selection; no forced consensus."""
from collections import Counter
import itertools
import numpy as np
from ..vsa2_stage11 import readout as ro,composition as co
from .geometry import unit

VIEWS=('mesh','spikes','combined',*(f'D{i+1}' for i in range(7)))

def features(es):
    branches=[d['branch'].detach().cpu().numpy() for e in es[1:] for d in e['dend']]
    return dict(dendrite=np.concatenate([d.ravel() for d in branches]),mesh=np.concatenate([e['mesh'].cpu().numpy().ravel() for e in es[1:]]),spikes=np.concatenate([e['spikes'].cpu().numpy().ravel() for e in es[1:]]),**{f'D{i+1}':np.concatenate([d[...,i].ravel() for d in branches]) for i in range(7)})

def vector(x):return unit(np.r_[unit(x['mesh']),unit(x['spikes'])])

def assignments(base,ys,probes):
    """Leave-one-fit-group-out discrimination loss under actual full-trajectory
    20% branch attenuation. No branch rewarded solely for conductance change."""
    a=np.stack([vector(x) for x in base]);y=np.array(ys);scores=np.zeros((7,4));support=np.zeros((7,4),int);effects=[]
    for k in range(7):
        loss=[[] for _ in range(4)];effects.append(float(sum(np.linalg.norm(vector(v)-a[j]) for j,v in probes[k])))
        for j,v in probes[k]:
            use=np.arange(len(a))!=j;alt=vector(v)
            for f,axis in enumerate(co.AXES):
                if any(not np.any(use&(y[:,f]==v0)) for v0 in range(len(axis))):continue
                mu=np.stack([unit(a[use&(y[:,f]==v0)].mean(0)) for v0 in range(len(axis))]);truth=y[j,f]
                def margin(z):
                    s=mu@z;return float(s[truth]-np.max(np.delete(s,truth)))
                loss[f].append(margin(a[j])-margin(alt))
        for f,l in enumerate(loss):
            support[k,f]=sum(v>1e-7 for v in l)
            if support[k,f]>=2 and np.mean(l)>1e-7 and effects[-1]>1e-7:scores[k,f]=np.mean(l)
    # Cover each factor where causal evidence exists; never assign an unsupported branch.
    result=[None]*7;unused=set(range(7))
    for f in sorted(range(4),key=lambda j:-scores[:,j].max()):
        if unused:
            k=max(unused,key=lambda k:(scores[k,f],-k))
            if scores[k,f]>0:result[k]=f;unused.remove(k)
    for k in unused:
        f=int(np.argmax(scores[k]))
        if scores[k,f]>0:result[k]=f
    return result,scores.tolist(),support.tolist(),effects

def decode_policy(models,thresholds,policy,x,mem):
    # Existing calibrated readouts; policy may select a single view, pair or refuse.
    allviews=ro.decode(models,thresholds,[[]]*4,x,mem);out=[]
    for i,ks in enumerate(policy):
        vals=[allviews[k+':qualified'][i] for k in ks]
        out.append(vals[0] if vals and vals[0] is not None and all(co.equal(vals[0],v) for v in vals[1:]) else None)
    return out

def select_policy(models,thresholds,cal,mem):
    opts=[(k,) for k in VIEWS]+list(itertools.combinations(VIEWS,2));policy=[];stats=[]
    decoded=[(ro.decode(models,thresholds,[[]]*4,x,mem),truth) for x,truth in cal]
    for i in range(4):
        candidates=[]
        for ks in opts:
            a=[]
            for values,truth in decoded:
                v=[values[k+':qualified'][i] for k in ks]
                f=v[0] if v[0] is not None and all(co.equal(v[0],z) for z in v[1:]) else None
                if f is not None:a.append(co.equal(f,truth[i]))
            if a and all(a):candidates.append((len(a),-len(ks),ks))
        best=max(candidates) if candidates else (0,0,())
        policy.append(best[2]);stats.append(best[0])
    return policy,stats
