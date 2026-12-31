"""Sharp 3/4-facet event envelopes under unknown joint dependence.

Bounded 27/81-cell transport LP with checked primal and dual certificates.
No dense D^k HKB tensor, invented point distribution, or factual authority.
"""
from dataclasses import dataclass
from itertools import product
from math import fsum
import numpy as np
from scipy.optimize import linprog
from experiments.knowledge_core_unification.hkb.contract import INDEX,require
from experiments.knowledge_core_unification.global_merge.experience_core import ExperienceCore
from ..y251.bounds import _simplex

def system(marginals,factorized=()):
    """Marginals and only declared qualified subset independence."""
    if type(marginals) is not tuple or len(marginals) not in (3,4):raise ValueError('bounded facet arity')
    n=len(marginals);p=tuple(_simplex(v) for v in marginals)
    if type(factorized) is not tuple or len(set(factorized))!=len(factorized) or any(type(i) is not int or not 0<=i<n for i in factorized):raise ValueError('factor indices')
    states=np.array(list(product(range(3),repeat=n)),int)
    A=[];b=[]
    for i,prob in enumerate(p):
        for j in range(3):A.append(states[:,i]==j);b.append(prob[j])
    # Explicit within-branch independence on fully witnessed, propagated subset.
    if len(factorized)>=2:
        for q in product(range(3),repeat=len(factorized)):
            A.append(np.all(states[:,factorized]==q,axis=1));b.append(float(np.prod([p[i][j] for i,j in zip(factorized,q,strict=True)])))
    return np.asarray(A,dtype=float),np.asarray(b,dtype=float),p,states

def optimum(A,b,c):
    """Lower bound by repaired feasible dual + checked primal gap."""
    r=linprog(c,A_eq=A,b_eq=b,bounds=(0,None),method='highs')
    if not r.success:return None
    x=np.asarray(r.x);y=np.asarray(r.eqlin.marginals)
    primal=float(c@x)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.min(x)<-1e-9 or np.max(abs(A@x-b))>1e-8:return None
    # The first three rows form a partition of every state, b[:3].sum()==1.
    # Subtract a common amount from that block to repair every dual inequality.
    violation=max(0.,float(np.max(A.T@y-c)))
    y=y.copy();y[:3]-=violation+1e-12
    if np.max(A.T@y-c)>1e-10:return None
    dual=float(b@y)-1e-12
    if primal-dual>1e-8 or dual-primal>1e-8:return None
    return (dual,primal,primal-dual)

def envelope(marginals,event,factorized=()):
    A,b,p,states=system(marginals,factorized)
    if type(event) is not tuple or len(event)!=len(states) or any(type(v) is not bool for v in event):raise ValueError('bounded Boolean event')
    c=np.asarray(event,dtype=float)
    soft={i for i,v in enumerate(p) if np.count_nonzero(v>1e-12)>1}
    if len(soft)<=1 or soft<=set(factorized):
        q=np.prod(np.stack([v[states[:,i]] for i,v in enumerate(p)]),axis=0)
        val=float(c@q)
        return (val,val,0.)
    l=optimum(A,b,c);h=optimum(A,b,-c)
    if l is None or h is None:return None
    lo=max(0.,min(1.,l[0]));hi=max(0.,min(1.,-h[0]))
    if lo>hi+1e-10:return None
    return min(lo,hi),hi,max(l[2],h[2])

@dataclass(frozen=True)
class MultiBounds:
    status:str
    generation:str
    packet_sha:str
    intervals:tuple
    max_gap:float
    execution_permitted:bool=False

def read_bounds(core,packet,view64,program,path,labels,events,**options):
    if type(core) is not ExperienceCore or type(labels) is not tuple or len(labels) not in (3,4) or len(set(labels))!=len(labels) or any(k not in INDEX for k in labels):
        raise ValueError('explicit current owner and three/four ordered facets')
    if type(events) is not tuple or not 1<=len(events)<=128 or any(type(e) is not tuple or len(e)!=3**len(labels) or any(type(v) is not bool for v in e) for e in events):
        raise ValueError('bounded Boolean event requests')
    gen=core.digest();j=core.read_alternatives(packet,view64,program,path,**options);sha=j.source.frame.packet_sha
    def refusal(status):return MultiBounds(status,gen,sha,(),0.)
    if gen!=j.source.generation or gen!=core.digest() or not program.current():return refusal('stale')
    if j.status!='inferred_alternatives' or not j.source.frame.branches:return refusal(j.status)
    factors=dict(j.factorized);rows=[]
    for b in j.source.frame.branches:
        d=dict(b.components)
        if any(k not in d for k in labels):return refusal('missing_facet')
        p=tuple(_simplex(d[k]) for k in labels)
        F=tuple(i for i,k in enumerate(labels) if b.dependence=='independent' and k in factors.get(b.identity,()))
        rows.append((b.mass,p,F))
    require(abs(fsum(r[0] for r in rows)-1.)<=1e-12,'branch mass')
    out=[];gap=0.
    for e in events:
        bounds=[(mass,envelope(p,e,F)) for mass,p,F in rows]
        if any(x is None for _,x in bounds):return refusal('numerically_uncertified')
        lo=fsum(m*x[0] for m,x in bounds);hi=fsum(m*x[1] for m,x in bounds)
        gap=max(gap,*(x[2] for _,x in bounds));out.append((max(0.,min(1.,lo)),max(0.,min(1.,hi))))
    if gen!=core.digest() or not program.current():return refusal('stale')
    return MultiBounds('bounded_inferred_candidate',gen,sha,tuple(out),gap)
