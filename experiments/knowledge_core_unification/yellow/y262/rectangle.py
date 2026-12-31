"""Sharp Cartesian-event bounds at up to 64 facets, without 3^arity tensor."""
from dataclasses import dataclass
from math import fsum,prod
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import INDEX,require
from experiments.knowledge_core_unification.global_merge.experience_core import ExperienceCore
from ..y251.bounds import _simplex

def rectangle(marginals,masks,factorized=(),negate=False):
    """Unknown coupling across blocks; qualified independent subset is one block.
    P(intersection) is sharp Fréchet bound across blocks, complement reverses it.
    """
    if type(marginals) is not tuple or not 1<=len(marginals)<=64 or type(masks) is not tuple or len(masks)!=len(marginals) or any(type(x) is not int or not 0<=x<=7 for x in masks) or type(negate) is not bool:
        raise ValueError('bounded facet masks')
    n=len(marginals)
    if type(factorized) is not tuple or len(set(factorized))!=len(factorized) or any(type(i) is not int or not 0<=i<n for i in factorized):raise ValueError('factor indices')
    p=[]
    for q,b in zip(marginals,masks,strict=True):
        q=_simplex(q);p.append(float(sum(q[i] for i in range(3) if b&(1<<i))))
    return _probabilities(p,factorized,negate)

def _probabilities(p,F,negate):
    blocks=[v for i,v in enumerate(p) if i not in F]
    if F:blocks.append(prod(p[i] for i in F))
    hi=max(0.,min(1.,min(blocks)));lo=max(0.,min(hi,fsum(blocks)-(len(blocks)-1)))
    if negate:lo,hi=1.-hi,1.-lo
    return lo,hi

@dataclass(frozen=True)
class Rectangles:
    status:str
    generation:str
    packet_sha:str
    results:tuple
    execution_permitted:bool=False

def read_rectangles(core,packet,view64,program,path,labels,requests,**options):
    if type(core) is not ExperienceCore or type(labels) is not tuple or not 1<=len(labels)<=64 or len(set(labels))!=len(labels) or any(k not in INDEX for k in labels):
        raise ValueError('explicit owner and bounded facets')
    if type(requests) is not tuple or not 1<=len(requests)<=512 or any(type(r) is not tuple or len(r)!=2 or type(r[0]) is not tuple or len(r[0])!=len(labels) or any(type(x) is not int or not 0<=x<=7 for x in r[0]) or type(r[1]) is not bool for r in requests):
        raise ValueError('bounded Cartesian events')
    gen=core.digest();j=core.read_alternatives(packet,view64,program,path,**options);sha=j.source.frame.packet_sha
    def refusal(status):return Rectangles(status,gen,sha,())
    if gen!=j.source.generation or gen!=core.digest() or not program.current():return refusal('stale')
    if j.status!='inferred_alternatives' or not j.source.frame.branches:return refusal(j.status)
    factors=dict(j.factorized);rows=[]
    for b in j.source.frame.branches:
        d=dict(b.components)
        if any(k not in d for k in labels):return refusal('missing_facet')
        # Precompute 8 event probabilities per actual witnessed facet, once.
        p=tuple(_simplex(d[k]) for k in labels)
        prob=tuple(tuple(float(sum(q[i] for i in range(3) if mask&(1<<i))) for mask in range(8)) for q in p)
        F=tuple(i for i,k in enumerate(labels) if b.dependence=='independent' and k in factors.get(b.identity,()))
        rows.append((b.mass,prob,F))
    require(abs(fsum(r[0] for r in rows)-1.)<=1e-12,'branch mass')
    out=[]
    for masks,negate in requests:
        v=[(mass,_probabilities([prob[i][mask] for i,mask in enumerate(masks)],F,negate)) for mass,prob,F in rows]
        lo=fsum(m*r[0] for m,r in v);hi=fsum(m*r[1] for m,r in v)
        out.append((max(0.,min(1.,lo)),max(0.,min(1.,hi))))
    if gen!=core.digest() or not program.current():return refusal('stale')
    return Rectangles('bounded_inferred_candidate',gen,sha,tuple(out))
