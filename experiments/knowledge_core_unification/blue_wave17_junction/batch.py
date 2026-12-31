"""One generation batch for overlapping knowledge trajectories.

Cache conditional factors only within a bounded call. Group by original cue
mask and ordered target set after inverse path projection. Source/current
checks at call start/end; no cached factual authority or external owner.
"""
from dataclasses import dataclass
import numpy as np
from ..hkb.contract import require
from .junction import Model,_product
from .path import Plan,_ISSUED

@dataclass(frozen=True)
class Result:
    status:str
    probability:object=None
    peak_cells:int=0
    execution_permitted:bool=False

def _infer(factors,c,t):
    items=[];peak=1
    for axes,count,array in factors:
        sel=tuple(c.get(i,slice(None))for i in axes)
        if count[sel].sum()==0:return Result('unobserved_cue_stratum')
        a=tuple(i for i in axes if i not in c);v=array[sel];peak=max(peak,array.size,v.size);items.append((a,v))
    remaining={i for a,_,_ in factors for i in a}-set(c)-set(t)
    while remaining:
        i=min(remaining,key=lambda i:(len(set(j for a,_ in items if i in a for j in a)),i));remaining.remove(i)
        linked=[f for f in items if i in f[0]];items=[f for f in items if i not in f[0]];axes,v=_product(linked);peak=max(peak,v.size);index=axes.index(i);items.append((tuple(j for j in axes if j!=i),v.sum(axis=index)))
    axes,v=_product(items);peak=max(peak,v.size);require(set(axes)==set(t) and v.sum()>0,'bad batch contraction');v=v.transpose(tuple(axes.index(i)for i in t));v=v/v.sum();return Result('inferred_candidate_only',v,peak)

def read_many(owner,model,program,requests):
    """Requests = tuple[(issued plan, terminal cue, ordered target facets)].

    One immutable owner/program generation per batch; wrong/forged subrequest
    rejects entire aggregate before executing any output. Returns independent
    owned arrays, no mutable alias to derived cache or raw source counts.
    """
    require(type(model) is Model and model.current(owner) and program.current(),'stale owner/program')
    require(type(requests) is tuple and 0<len(requests)<=4096,'bounded requests')
    generation=owner.digest();md=model.digest();pd=program.digest;normalized=[];verified=set()
    for plan,cue,targets in requests:
        require(type(plan) is Plan,'issued path');i=id(plan)
        if i not in verified:
            record=_ISSUED.get(i);require(record is not None and record[0]() is plan and record[1]==plan.digest() and plan.model==md and plan.theta==pd,'stale/forged path');verified.add(i)
        index={dest:(src,perm)for src,dest,perm in plan.mapping};require(type(cue) is dict and all(type(i) is int and i in index and type(v) is int and 0<=v<3 for i,v in cue.items()),'terminal cue')
        require(type(targets) is tuple and len(targets)>0 and len(set(targets))==len(targets) and all(type(i) is int and i in index and i not in cue for i in targets),'terminal targets')
        c=tuple(sorted((model.facets.index(index[i][0]),index[i][1].index(v))for i,v in cue.items()));t=tuple(model.facets.index(index[i][0])for i in targets);perms=tuple(index[i][1] for i in targets);normalized.append((c,t,perms))
    # bounded aggregate outputs; exact materialization only requested tensors
    require(sum(3**len(t) for _,t,_ in normalized)<=1000000,'aggregate target tensor cap')
    factors=[(f.axes,np.asarray(f.counts).reshape((3,)*len(f.axes)),f.conditional(model.alpha))for f in model.factors]
    cache={};rows=[]
    for c,t,perms in normalized:
        key=c,t
        if key not in cache:cache[key]=_infer(factors,dict(c),t)
        row=cache[key]
        if row.probability is None:rows.append(row);continue
        q=row.probability.copy()
        for axis,perm in enumerate(perms):q=np.take(q,np.argsort(perm),axis=axis)
        rows.append(Result(row.status,q,row.peak_cells))
    require(owner.digest()==generation and model.current(owner) and program.current() and program.digest==pd,'generation changed during batch')
    return tuple(rows),dict(requests=len(rows),unique_source_queries=len(cache),path_plans=len(verified),execution_permitted=False)
