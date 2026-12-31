"""Sharp conditional event bounds over joint alternative transportation vertices.
No point coupling is invented; condition must have guaranteed positive support.
"""
from dataclasses import dataclass
from itertools import combinations
from math import fsum
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import INDEX,require
from experiments.knowledge_core_unification.global_merge.experience_core import ExperienceCore
from ..y251.bounds import _simplex

def _bases():
    A=np.zeros((5,9),dtype=np.int64)
    for i in range(3):A[i,i*3:i*3+3]=1
    for j in range(2):A[3+j,j::3]=1
    columns=[];inverse=[]
    for inds in combinations(range(9),5):
        a=A[:,inds]
        if abs(round(float(np.linalg.det(a))))!=1:continue
        inv=np.rint(np.linalg.inv(a)).astype(np.int64)
        if not np.array_equal(a@inv,np.eye(5,dtype=np.int64)):raise RuntimeError('invalid integer tree basis')
        columns.append(inds);inverse.append(inv)
    c=np.array(columns,dtype=np.int64);i=np.stack(inverse)
    # K_3,3 has 3^4=81 spanning trees.
    assert len(c)==81
    return tuple(map(tuple,c.tolist())),tuple(tuple(map(tuple,x.tolist())) for x in i)
COLUMNS,INVERSES=_bases()

def vertices(p,q):
    p=_simplex(p);q=_simplex(q)
    col=np.array(COLUMNS);inv=np.asarray(INVERSES)
    vals=inv@np.r_[p,q[:2]]
    ok=np.min(vals,axis=1)>=-1e-12
    vals=np.maximum(vals[ok],0.);col=col[ok]
    out=np.zeros((len(col),9));out[np.arange(len(out))[:,None],col]=vals
    out=out.reshape(-1,3,3)
    if not len(out) or not np.allclose(out.sum(2),p,atol=2e-12,rtol=0.) or not np.allclose(out.sum(1),q,atol=2e-12,rtol=0.):raise ValueError('infeasible marginal vertices')
    return out.reshape(-1,9)

def mixtures(branches):
    """Diagnostic: explicit masses/marginals, independent flags from qualified reader."""
    if type(branches) is not tuple or not 1<=len(branches)<=2:raise ValueError('one or two alternatives')
    polytopes=[]
    for mass,p,q,known in branches:
        if type(known) is not bool or not np.isfinite(mass) or not 0<mass<=1:raise ValueError('positive mass')
        p=_simplex(p);q=_simplex(q)
        x=np.outer(p,q).reshape(1,9) if known else vertices(p,q)
        polytopes.append(float(mass)*x)
    if abs(fsum(x[0] for x in branches)-1.)>1e-12:raise ValueError('normalized branches')
    return polytopes[0] if len(polytopes)==1 else (polytopes[0][:,None,:]+polytopes[1][None,:,:]).reshape(-1,9)

def _mask(x):
    if type(x) is not tuple or len(x)!=9 or any(type(b) is not bool for b in x):raise ValueError('Boolean event')
    return np.array(x,dtype=bool)

@dataclass(frozen=True)
class Conditional:
    status:str
    condition_mass:tuple
    interval:tuple|None

def conditional(mix,event,given):
    e=_mask(event);g=_mask(given);x=np.asarray(mix)
    if x.ndim!=2 or x.shape[1]!=9 or not 1<=len(x)<=6561 or not np.isfinite(x).all() or np.min(x)<-1e-12 or not np.allclose(x.sum(1),1.,atol=2e-12,rtol=0.):raise ValueError('finite mixture vertices')
    d=x[:,g].sum(1);lo=float(d.min());hi=float(d.max())
    support=(max(0.,min(1.,lo)),max(0.,min(1.,hi)))
    if lo<=1e-10:return Conditional('condition_not_guaranteed',support,None)
    a=x[:,e&g].sum(1)/d
    return Conditional('bounded_inferred_candidate',support,(max(0.,min(1.,float(a.min()))),max(0.,min(1.,float(a.max())))))

@dataclass(frozen=True)
class Result:
    status:str
    generation:str
    packet_sha:str
    results:tuple
    vertex_count:int
    execution_permitted:bool=False

def read_conditional(core,packet,view64,program,path,left,right,requests,**options):
    if type(core) is not ExperienceCore or left not in INDEX or right not in INDEX or left==right:raise ValueError('explicit core and ordered facets')
    if type(requests) is not tuple or not 1<=len(requests)<=256 or any(type(x) is not tuple or len(x)!=2 for x in requests):raise ValueError('bounded conditional events')
    for e,g in requests:_mask(e);_mask(g)
    gen=core.digest();j=core.read_alternatives(packet,view64,program,path,**options);sha=j.source.frame.packet_sha
    def refusal(status):return Result(status,gen,sha,(),0)
    if gen!=j.source.generation or gen!=core.digest() or not program.current():return refusal('stale')
    if j.status!='inferred_alternatives' or not j.source.frame.branches:return refusal(j.status)
    factors=dict(j.factorized);rows=[]
    for b in j.source.frame.branches:
        d=dict(b.components)
        if left not in d or right not in d:return refusal('missing_facet')
        p,q=_simplex(d[left]),_simplex(d[right])
        known=bool(np.count_nonzero(p>1e-12)<=1 or np.count_nonzero(q>1e-12)<=1
               or (b.dependence=='independent' and {left,right}<=set(factors.get(b.identity,()))))
        rows.append((b.mass,p,q,known))
    require(abs(fsum(b[0] for b in rows)-1.)<=1e-12,'branch mass')
    mix=mixtures(tuple(rows));result=tuple(conditional(mix,e,g) for e,g in requests)
    if gen!=core.digest() or not program.current():return refusal('stale')
    return Result('conditional_candidate',gen,sha,result,len(mix))
