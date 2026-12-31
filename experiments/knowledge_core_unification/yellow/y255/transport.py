"""Experimental fixed-odds association transport, not a factual joint distribution."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import INDEX,encode
from experiments.knowledge_core_unification.hkb.superposition import _probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y251.bounds import _simplex
from ..y254.cohort import Coupling

def ipf(prior,p,q,*,max_steps=512):
    """I-projection onto target marginals; feasible positive support only."""
    a=np.asarray(prior,dtype=float);p=_simplex(p);q=_simplex(q)
    if a.shape!=(3,3) or not np.isfinite(a).all() or np.min(a)<=0 or not 1<=max_steps<=4096 or type(max_steps) is not int:
        raise ValueError('positive prior and bounded projection')
    left=p>0;right=q>0;z=a[np.ix_(left,right)].copy()
    pp=p[left];qq=q[right]
    for i in range(max_steps):
        z*= (pp/z.sum(1))[:,None];z*= (qq/z.sum(0))[None,:]
        if max(float(np.max(abs(z.sum(1)-pp))),float(np.max(abs(z.sum(0)-qq))))<=1e-12:
            out=np.zeros((3,3));out[np.ix_(left,right)]=z
            return out,i+1
    return None,max_steps

@dataclass(frozen=True)
class Transport:
    status:str
    generation:str
    source_pins:tuple
    distribution:tuple|None
    iterations:int
    execution_permitted:bool=False

def propose(plan,key,*,assume_invariant_association=False):
    """Only an explicit population hypothesis; held query is source-qualified.
    Actual association transfer must be separately validated. Never override
    the shared unknown-dependence robust event bounds.
    """
    if type(plan) is not Coupling or type(assume_invariant_association) is not bool or type(key) is not tuple or len(key)!=7:
        raise ValueError('explicit current coupling and typed source key')
    m=plan.memory
    def deny(status,pins=(),steps=0):return Transport(status,m.generation,pins,None,steps)
    if not assume_invariant_association:return deny('assumption_required')
    distribution=plan.inferred_distribution()
    if distribution is None:return deny('unqualified_or_stale')
    if key[:5]+(key[6],)!=plan.context or any(key==k for k,_ in plan.witnesses):return deny('wrong_scope_or_training_source')
    status,field=m.recover(key)
    if status!='recovered':return deny(status)
    f=factual(m.owner,_probe(key));slot=next((s for p in m.pages for s in p.slots if s.key==key),None)
    if f.evidence.status!='observed' or slot is None or slot.proof!=sha256(encode(f.evidence.pins)).hexdigest():return deny('unwitnessed')
    if tuple((a,b) for a,b,_ in field.rows)!=tuple((a,b) for a,b,_ in f.paired.rows) or not np.allclose(values(field),values(f.paired),atol=1e-8,rtol=0.):return deny('interference')
    # No training/validation witness group may be recycled as independent query evidence.
    old_groups={pin[2] for _,pins in plan.witnesses for pin in pins}
    old_sources={pin[0] for _,pins in plan.witnesses for pin in pins}
    if any(pin[0] in old_sources or pin[2] in old_groups for pin in f.evidence.pins):return deny('source_overlap')
    d={i:p for i,_,p in field.rows};a,b=map(INDEX.__getitem__,plan.facets)
    if a not in d or b not in d:return deny('missing_facet')
    q,steps=ipf(distribution,d[a],d[b])
    if not plan.current():return deny('stale')
    if q is None:return deny('projection_uncertified',f.evidence.pins,steps)
    return Transport('inferred_association_hypothesis',m.generation,f.evidence.pins,tuple(tuple(map(float,x)) for x in q),steps)
