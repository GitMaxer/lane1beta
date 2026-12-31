"""Vectorized sharp event cuts on the same live ExperienceCore generation."""
from math import fsum
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import INDEX,require
from experiments.knowledge_core_unification.global_merge.experience_core import ExperienceCore
from ..y251.bounds import Bounds,_simplex

# Exact enumeration of the eight possible left-side cuts.
CUTS=np.array([[(b>>i)&1 for i in range(3)] for b in range(8)],dtype=bool)
CUTS.setflags(write=False)

def batch_envelope(p,q,masks):
    p=_simplex(p);q=_simplex(q);x=np.asarray(masks)
    if x.ndim!=3 or x.shape[1:]!=(3,3) or not 1<=len(x)<=512 or x.dtype!=np.bool_:
        raise ValueError('bounded Boolean event panel')
    off=1.-CUTS@p
    def maxflow(e):
        reachable=np.any(e[:,None,:,:]&CUTS[None,:,:,None],axis=2)
        return np.clip(np.min(off[None,:]+reachable@q,axis=1),0.,1.)
    hi=maxflow(x);lo=np.clip(1.-maxflow(~x),0.,hi)
    return np.stack((lo,hi),axis=1)

def read_batch(core,packet,view64,program,path,left,right,events,*,given_left=None,**options):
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
    masks=np.asarray(events,dtype=bool).reshape(-1,3,3)
    if cond is not None:masks=masks&cond[None,:,None]
    result=np.zeros((len(events),2))
    for mass,p,q,known in rows:
        if known:
            vals=np.sum(masks*np.outer(p,q),axis=(1,2))
            result+=mass*vals[:,None]
        else:result+=mass*batch_envelope(p,q,masks)
    result=np.clip(result/denom,0.,1.)
    if gen!=core.digest() or not program.current():return refusal('stale')
    return Bounds('bounded_inferred_candidate',gen,sha,tuple(tuple(map(float,x)) for x in result),exact is not None,denom)
