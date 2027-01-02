"""One-call current phase support, independent explicit source projections."""
from dataclasses import dataclass,field
import numpy as np
from ..hkb.contract import Query
from .current_facet_scope import _CurrentFacetScope,_CurrentFramePool
from .current_fpe_alignment import FPEAlignmentProof,FPEProjection,_prepare,fit_current_fpe_alignment,_project_from_current

@dataclass(frozen=True)
class FPEProjectionRequest:
    request:object
    depths:tuple
    missing:str='free'

@dataclass(frozen=True)
class FPEProjectionBatch:
    status:str
    projections:tuple
    source_calls:int
    source_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def batch_project_current_fpe_alignment(body,*,proof,requests,max_reads=4096):
    if type(proof)is not FPEAlignmentProof or type(requests)is not tuple or not 1<=len(requests)<=64:
        raise ValueError('bounded typed current projection batch')
    if any(type(r)is not FPEProjectionRequest or type(r.depths)is not tuple or r.missing not in ('free','refuse')for r in requests):
        raise ValueError('typed current per-query projection')
    spec=proof.specs[0]
    held=tuple(r.request for r in requests)
    all_scopes=(_CurrentFacetScope(body,proof.namespace,spec,(),held,max_reads),)
    prior=Query.parse(proof.fit[0].left.packet).orientations[0]
    support_anchor={p.left.anchor for p in (*proof.fit,*proof.cal)}
    support_id={p.left.identity for p in (*proof.fit,*proof.cal)}
    ks=[]
    for r in requests:
        k=np.asarray(r.depths)
        if k.shape!=(len(spec.labels),)or k.dtype.kind not in 'iu' or (k<0).any()or(k>16).any():raise ValueError('bounded source projection depth')
        ks.append(k.astype(np.int64,copy=True))
        if r.request.anchor in support_anchor or r.request.identity in support_id:raise ValueError('query support identity overlap')
        o=Query.parse(r.request.packet).orientations[0]
        if (o.predicate,o.from_role,o.to_role)!=(prior.predicate,prior.from_role,prior.to_role):raise ValueError('query role orientation changed')
    _,support_scopes=_prepare(body,proof.namespace,proof.specs,proof.basis_a,proof.basis_b,
                             proof.fit,proof.cal,proof.permute,proof.tolerance,max_reads)
    declared={pk for s in (*support_scopes,*all_scopes) for pk in s.packets.values()}
    if len(declared)>max_reads:return FPEProjectionBatch('insufficient_query_budget',(),0,0)
    if sum(map(len,declared))+sum(sum(map(len,s.spec.packets))for s in (*support_scopes,*all_scopes))>16<<20:raise ValueError('aggregate phase projection raw cap')
    epoch=_CurrentFramePool(body,proof.namespace,declared)
    try:
        actual=fit_current_fpe_alignment(body,namespace=proof.namespace,specs=proof.specs,basis_a=proof.basis_a,basis_b=proof.basis_b,
          fit=proof.fit,cal=proof.cal,permute=proof.permute,tolerance=proof.tolerance,max_reads=max_reads)
        epoch.guard()
        if actual.proof!=proof:return FPEProjectionBatch('stale_or_unqualified_alignment',(),actual.source_calls,actual.source_bytes)
        results=[]
        for r,k in zip(requests,ks):
            scope=_CurrentFacetScope(body,proof.namespace,spec,(),(r.request,),max_reads,epoch)
            if scope.status!='ready':return FPEProjectionBatch(scope.status,(),actual.source_calls+epoch.source_calls,actual.source_bytes+epoch.source_bytes)
            p,why,source=scope.current(r.request)
            results.append(_project_from_current(proof,scope,r.request,k,r.missing,p,why,source,actual.source_calls+scope.source_calls,actual.source_bytes+scope.source_bytes))
        epoch.guard()
        return FPEProjectionBatch('complete',tuple(results),actual.source_calls+epoch.source_calls,actual.source_bytes+epoch.source_bytes)
    finally:epoch.close()
