"""Exact common-source training of explicitly bounded, alternate local metrics."""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode
from .current_facet_scope import _CurrentFramePool,_CurrentFacetScope
from .current_contrastive_atlas import _preflight,_collect_orientation_support,_derive_orientation

@dataclass(frozen=True)
class OrientationFamilyArm:
    key:str
    mode:str
    regs:tuple=(.001,.01,.1,1.)
    maxiter:int=96

@dataclass(frozen=True)
class OrientationFamilyItem:
    key:str
    proof:object
    eligible_under_budget:bool
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class CurrentOrientationFamily:
    status:str
    items:tuple
    selected_key:str|None
    serving_budget_bytes:int
    source_calls:int
    source_bytes:int
    standalone_equivalent_source_calls:int
    standalone_equivalent_source_bytes:int
    source_binding_sha:str|None
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def fit_current_orientation_family(body,*,namespace,specs,fit,select,arms,serving_budget_bytes,max_reads=4096):
    if (type(body)is not KnowledgeBody or type(arms)is not tuple or not 1<=len(arms)<=8 or
        any(type(a)is not OrientationFamilyArm or type(a.key)is not str or not 1<=len(a.key)<=256 for a in arms)or len({a.key for a in arms})!=len(arms)or
        type(serving_budget_bytes)is not int or not 1<=serving_budget_bytes<=1<<20):
        raise ValueError('bounded explicit orientation alternatives and serving budget')
    declared=set();seen=None
    for a in arms:
        rows,scopes,pks=_preflight(body,namespace,specs,fit,select,a.mode,a.regs,a.maxiter,max_reads)
        if seen is not None and seen!=pks:raise ValueError('different source support cannot share orientation family')
        seen=pks;declared|=pks
    def preliminary(status):return CurrentOrientationFamily(status,(),None,serving_budget_bytes,0,0,0,0,None)
    if len(declared)>max_reads:return preliminary('insufficient_read_budget')
    if any(s.status!='ready'for s in scopes):return preliminary(next(s.status for s in scopes if s.status!='ready'))
    pool=_CurrentFramePool(body,namespace,declared)
    try:
        scopes=tuple(_CurrentFacetScope(body,namespace,s,(),tuple(getattr(p,k)for p in rows),max_reads,pool)for s,k in zip(specs,('left','right')))
        status,prepared=_collect_orientation_support(rows,scopes,fit)
        if prepared is None:
            return CurrentOrientationFamily(status,(),None,serving_budget_bytes,pool.source_calls,pool.source_bytes,pool.source_calls*len(arms),pool.source_bytes*len(arms),None)
        items=[]
        for a in arms:
            proof=_derive_orientation(namespace,specs,fit,select,a.mode,a.regs,a.maxiter,prepared);pool.guard()
            items.append(OrientationFamilyItem(a.key,proof,proof.model.converged and proof.model.model_bytes<=serving_budget_bytes))
        eligible=[i for i,z in enumerate(items)if z.eligible_under_budget]
        winner=max(eligible,key=lambda i:(items[i].proof.selection_mrr,-items[i].proof.model.model_bytes,-i))if eligible else None
        selected=None if winner is None else items[winner].key
        digest=sha256(encode(dict(version='goa.current-orientation-family.v1',namespace=namespace,arms=tuple((a.key,a.mode,a.regs,a.maxiter,z.proof.binding_sha,z.eligible_under_budget)for a,z in zip(arms,items,strict=True)),
            model_budget=serving_budget_bytes,selected=selected))).hexdigest()
        pool.guard()
        return CurrentOrientationFamily('candidate_orientation_family_only'if selected is not None else'no_converged_arm_under_budget',
            tuple(items),selected,serving_budget_bytes,pool.source_calls,pool.source_bytes,pool.source_calls*len(arms),pool.source_bytes*len(arms),digest)
    finally:pool.close()
