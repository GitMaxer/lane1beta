"""Sharp additive graph costs on forest-structured unknown multi-facet couplings.
Cycle case is a safe local relaxation, explicitly not sharp.
"""
from dataclasses import dataclass
from math import fsum
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import INDEX,require
from experiments.knowledge_core_unification.global_merge.experience_core import ExperienceCore
from ..y251.bounds import _simplex
from ..y253.conditional import vertices

def _cost(x,n):
    if type(x) is not tuple or len(x)!=n or any(type(v) not in (int,float) or not np.isfinite(v) or abs(v)>16. for v in x):raise ValueError('bounded real cost')
    return np.array(x,float)
def validate(n,edges,unary):
    if type(n) is not int or not 1<=n<=64 or type(edges) is not tuple or len(edges)>128 or type(unary) is not tuple or len(unary)>64:raise ValueError('bounded graph')
    e=[];u=[];seen=set();parent=list(range(n));forest=True
    def root(i):
        while parent[i]!=i:i=parent[i]
        return i
    for term in edges:
        if type(term) is not tuple or len(term)!=3:raise ValueError('edge (i,j,cost)')
        i,j,x=term
        if type(i) is not int or type(j) is not int or not 0<=i<j<n or (i,j) in seen:raise ValueError('unique ordered edges')
        seen.add((i,j));e.append((i,j,_cost(x,9)))
        a,b=root(i),root(j)
        if a==b:forest=False
        else:parent[b]=a
    seen=set()
    for term in unary:
        if type(term) is not tuple or len(term)!=2:raise ValueError('unary term')
        i,x=term
        if type(i) is not int or not 0<=i<n or i in seen:raise ValueError('unique unary')
        seen.add(i);u.append((i,_cost(x,3)))
    return tuple(e),tuple(u),forest

def _interval(p,edges,unary,forest,F):
    soft={i for i,v in enumerate(p) if np.count_nonzero(v>1e-12)>1}
    full=soft<=set(F) or len(soft)<=1
    # Partial qualified independence beyond one soft factor imposes joint restrictions
    # not guaranteed by local tree gluing; use conservative relaxation, not exact.
    partial=len(soft&set(F))>=2 and not full
    lo=[];hi=[]
    for i,c in unary:lo.append(float(p[i]@c));hi.append(lo[-1])
    for i,j,c in edges:
        known=full or i not in soft or j not in soft or {i,j}<=set(F)
        if known:
            v=float(np.outer(p[i],p[j]).ravel()@c);lo.append(v);hi.append(v)
        else:
            costs=vertices(p[i],p[j])@c;lo.append(float(costs.min()));hi.append(float(costs.max()))
    return fsum(lo),fsum(hi),bool(full or (forest and not partial))

def interval(marginals,edges,unary=(),factorized=()):
    if type(marginals) is not tuple or type(factorized) is not tuple or len(set(factorized))!=len(factorized) or any(type(i) is not int or not 0<=i<len(marginals) for i in factorized):raise ValueError('qualified subset')
    e,u,f=validate(len(marginals),edges,unary);p=tuple(_simplex(v) for v in marginals)
    return _interval(p,e,u,f,factorized)

@dataclass(frozen=True)
class GraphResult:
    status:str
    generation:str
    packet_sha:str
    interval:tuple|None
    exact:bool
    execution_permitted:bool=False

def read_graph(core,packet,view64,program,path,labels,edges,unary=(),**options):
    if type(core) is not ExperienceCore or type(labels) is not tuple or not 1<=len(labels)<=64 or len(set(labels))!=len(labels) or any(k not in INDEX for k in labels):
        raise ValueError('explicit owner and bounded facets')
    e,u,forest=validate(len(labels),edges,unary)
    gen=core.digest();j=core.read_alternatives(packet,view64,program,path,**options);sha=j.source.frame.packet_sha
    def refusal(status):return GraphResult(status,gen,sha,None,False)
    if gen!=j.source.generation or gen!=core.digest() or not program.current():return refusal('stale')
    if j.status!='inferred_alternatives' or not j.source.frame.branches:return refusal(j.status)
    factors=dict(j.factorized);rows=[]
    for b in j.source.frame.branches:
        d=dict(b.components)
        if any(k not in d for k in labels):return refusal('missing_facet')
        p=tuple(_simplex(d[k]) for k in labels)
        F=tuple(i for i,k in enumerate(labels) if b.dependence=='independent' and k in factors.get(b.identity,()))
        rows.append((b.mass,_interval(p,e,u,forest,F)))
    require(abs(fsum(r[0] for r in rows)-1.)<=1e-12,'branch mass')
    result=(fsum(m*r[0] for m,r in rows),fsum(m*r[1] for m,r in rows));exact=all(r[2] for _,r in rows)
    if gen!=core.digest() or not program.current():return refusal('stale')
    return GraphResult('sharp_additive_candidate' if exact else 'safe_local_relaxation',gen,sha,result,exact)
