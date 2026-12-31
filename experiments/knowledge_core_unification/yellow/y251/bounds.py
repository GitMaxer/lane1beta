"""Sharp finite event bounds from same-owner joint alternative read.
Unknown dependence stays unknown: no invented product distribution or authority.
"""
from dataclasses import dataclass
from math import fsum
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import INDEX,require
from experiments.knowledge_core_unification.global_merge.experience_core import ExperienceCore

def _simplex(v):
    x=np.asarray(v,dtype=float)
    if x.shape!=(3,) or not np.isfinite(x).all() or np.min(x)<-1e-12 or abs(float(x.sum())-1)>1e-10:raise ValueError('finite probability simplex')
    x=np.maximum(x,0.)
    return x/x.sum()

def max_event(p,q,event):
    """Exact bipartite max-flow via all 2^3 left cuts (Hall capacity)."""
    return min(1.,max(0.,min(
        1.-float(p[s].sum())+float(q[np.any(event[s],axis=0)].sum())
        for s in (np.array([(b>>i)&1 for i in range(3)],dtype=bool) for b in range(8)))))

def envelope(p,q,event):
    p=_simplex(p);q=_simplex(q);event=np.asarray(event)
    if event.shape!=(3,3) or event.dtype!=np.bool_:raise ValueError('3x3 Boolean event')
    high=max_event(p,q,event);low=1.-max_event(p,q,~event)
    return max(0.,min(low,high)),high

@dataclass(frozen=True)
class Bounds:
    status:str
    generation:str
    packet_sha:str
    bounds:tuple
    exact_joint_available:bool
    denominator:float|None
    execution_permitted:bool=False

def read_bounds(core,packet,view64,program,path,left,right,events,*,given_left=None,**options):
    """Compute bounded events directly from a fresh trusted same-owner read.
    An event is a tuple of 9 Python bools in row-major order. Optional given_left
    conditions on an explicitly selected subset of left states; its mass is a
    known marginal, not an independence assumption.
    """
    if type(core) is not ExperienceCore or left not in INDEX or right not in INDEX or left==right:raise ValueError('explicit core and ordered facets')
    if type(events) is not tuple or not 1<=len(events)<=512 or any(type(e) is not tuple or len(e)!=9 or any(type(b) is not bool for b in e) for e in events):raise ValueError('bounded Boolean events')
    cond=None
    if given_left is not None:
        if type(given_left) is not tuple or not 1<=len(given_left)<=3 or any(type(i) is not int or not 0<=i<3 for i in given_left) or len(set(given_left))!=len(given_left):raise ValueError('explicit left event')
        cond=np.array([i in given_left for i in range(3)])
    gen=core.digest();j=core.read_alternatives(packet,view64,program,path,**options);sha=j.source.frame.packet_sha
    def refusal(status):return Bounds(status,gen,sha,(),False,None)
    if gen!=j.source.generation or gen!=core.digest() or not program.current():return refusal('stale')
    if j.status!='inferred_alternatives' or not j.source.frame.branches:return refusal(j.status)
    exact=j.pair(left,right);factors=dict(j.factorized);rows=[]
    for b in j.source.frame.branches:
        d=dict(b.components)
        if left not in d or right not in d:return refusal('missing_facet')
        p,q=_simplex(d[left]),_simplex(d[right])
        known=(np.count_nonzero(p>1e-12)<=1 or np.count_nonzero(q>1e-12)<=1
               or (b.dependence=='independent' and {left,right}<=set(factors.get(b.identity,()))))
        rows.append((b.mass,p,q,known))
    require(abs(fsum(b[0] for b in rows)-1.)<=1e-12,'branch mass')
    denom=1. if cond is None else fsum(m*float(p[cond].sum()) for m,p,q,_ in rows)
    if denom<=1e-12:return refusal('zero_condition')
    result=[]
    for raw in events:
        event=np.asarray(raw,dtype=bool).reshape(3,3)
        if cond is not None:event=event&cond[:,None]
        lo=hi=0.
        for mass,p,q,known in rows:
            if known:
                a=b=float(np.sum(np.outer(p,q)[event]))
            else:a,b=envelope(p,q,event)
            lo+=mass*a;hi+=mass*b
        result.append((max(0.,min(1.,lo/denom)),max(0.,min(1.,hi/denom))))
    if gen!=core.digest() or not program.current():return refusal('stale')
    return Bounds('bounded_inferred_candidate',gen,sha,tuple(result),exact is not None,denom)
