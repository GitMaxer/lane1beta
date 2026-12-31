"""Sharp conditional Cartesian events, 1..64 facets and up to two alternatives.
Unknown block coupling retained; no 3^n table or fictitious joint distribution.
"""
from dataclasses import dataclass
from math import fsum,prod
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import INDEX,require
from experiments.knowledge_core_unification.global_merge.experience_core import ExperienceCore
from ..y251.bounds import _simplex

def _masks(m,n):
    if type(m) is not tuple or len(m)!=n or any(type(x) is not int or not 0<=x<=7 for x in m):raise ValueError('bounded facet masks')

def _vertices(f,c,F):
    """Vertices of feasible (D=P(all F_i), N=P(all C_i⊆F_i)).
    Collapse explicitly independent facet subset into one block.
    """
    if F:
        ff=[f[i] for i in range(len(f)) if i not in F]+[prod(f[i] for i in F)]
        cc=[c[i] for i in range(len(c)) if i not in F]+[prod(c[i] for i in F)]
    else:ff=list(f);cc=list(c)
    if len(ff)==1:return np.array([(ff[0],cc[0])],dtype=float)
    low=max(0.,fsum(ff)-(len(ff)-1));high=min(ff);loss=fsum(x-y for x,y in zip(ff,cc,strict=True));cap=min(cc)
    low=min(low,high)
    d=sorted({low,high,*[v for v in (loss,cap) if low<=v<=high]})
    out=[]
    for x in d:
        lo=max(0.,x-loss);hi=min(x,cap)
        if lo>hi+1e-10:raise ValueError('infeasible nested event')
        out.extend(((x,min(lo,hi)),(x,hi)))
    return np.array(out,dtype=float)

@dataclass(frozen=True)
class ConditionalRectangle:
    status:str
    condition_mass:tuple
    interval:tuple|None

def _mix(sets,negate):
    x=sets[0] if len(sets)==1 else (sets[0][:,None,:]+sets[1][None,:,:]).reshape(-1,2)
    d=x[:,0];lo=float(d.min());hi=float(d.max());support=(max(0.,min(1.,lo)),max(0.,min(1.,hi)))
    if lo<=1e-10:return ConditionalRectangle('condition_not_guaranteed',support,None)
    a=x[:,1]/d;lower=max(0.,min(1.,float(a.min())));upper=max(0.,min(1.,float(a.max())))
    if negate:lower,upper=1.-upper,1.-lower
    return ConditionalRectangle('bounded_inferred_candidate',support,(lower,upper))

def conditional(branches,event,given,negate=False):
    """Each branch is (mass, marginal tuple, qualified independent facet indices)."""
    if type(branches) is not tuple or not 1<=len(branches)<=2 or type(negate) is not bool:raise ValueError('bounded branch mixture')
    sets=[];n=len(branches[0][1]);_masks(event,n);_masks(given,n)
    if not 1<=n<=64:raise ValueError('bounded facets')
    for mass,p,F in branches:
        if not np.isfinite(mass) or not 0<mass<=1 or len(p)!=n or type(F) is not tuple or len(set(F))!=len(F) or any(type(i) is not int or not 0<=i<n for i in F):raise ValueError('qualified subset')
        p=tuple(_simplex(q) for q in p)
        f=[float(sum(q[j] for j in range(3) if g&(1<<j))) for q,g in zip(p,given,strict=True)]
        c=[float(sum(q[j] for j in range(3) if (e&g)&(1<<j))) for q,e,g in zip(p,event,given,strict=True)]
        sets.append(float(mass)*_vertices(f,c,F))
    require(abs(fsum(r[0] for r in branches)-1.)<=1e-12,'branch mass')
    return _mix(sets,negate)

@dataclass(frozen=True)
class Result:
    status:str
    generation:str
    packet_sha:str
    results:tuple
    execution_permitted:bool=False

def read_conditional(core,packet,view64,program,path,labels,requests,**options):
    if type(core) is not ExperienceCore or type(labels) is not tuple or not 1<=len(labels)<=64 or len(set(labels))!=len(labels) or any(k not in INDEX for k in labels):
        raise ValueError('explicit owner and bounded facets')
    n=len(labels)
    if type(requests) is not tuple or not 1<=len(requests)<=256 or any(type(r) is not tuple or len(r)!=3 or type(r[2]) is not bool for r in requests):raise ValueError('bounded Cartesian conditional events')
    for e,g,_ in requests:_masks(e,n);_masks(g,n)
    gen=core.digest();j=core.read_alternatives(packet,view64,program,path,**options);sha=j.source.frame.packet_sha
    def refusal(status):return Result(status,gen,sha,())
    if gen!=j.source.generation or gen!=core.digest() or not program.current():return refusal('stale')
    if j.status!='inferred_alternatives' or not j.source.frame.branches:return refusal(j.status)
    factors=dict(j.factorized);rows=[]
    for b in j.source.frame.branches:
        d=dict(b.components)
        if any(k not in d for k in labels):return refusal('missing_facet')
        p=tuple(_simplex(d[k]) for k in labels)
        prob=tuple(tuple(float(sum(q[i] for i in range(3) if mask&(1<<i))) for mask in range(8)) for q in p)
        F=tuple(i for i,k in enumerate(labels) if b.dependence=='independent' and k in factors.get(b.identity,()))
        rows.append((b.mass,prob,F))
    require(abs(fsum(r[0] for r in rows)-1.)<=1e-12,'branch mass')
    result=[]
    for e,g,neg in requests:
        sets=[]
        for mass,prob,F in rows:
            f=[prob[i][v] for i,v in enumerate(g)];c=[prob[i][a&v] for i,(a,v) in enumerate(zip(e,g,strict=True))]
            sets.append(mass*_vertices(f,c,F))
        result.append(_mix(sets,neg))
    if gen!=core.digest() or not program.current():return refusal('stale')
    return Result('conditional_candidate',gen,sha,tuple(result))
