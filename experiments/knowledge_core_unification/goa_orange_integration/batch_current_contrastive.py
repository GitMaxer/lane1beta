"""One current explicit source qualification for a bounded ranking batch."""
from dataclasses import dataclass,field
from .current_facet_scope import _CurrentFramePool
from .current_contrastive_atlas import ContrastiveAtlasProof,_prepare_rank,_fit_proof,_rank_from_current

@dataclass(frozen=True)
class ContrastiveRankRequest:
    query:object
    candidates:tuple

@dataclass(frozen=True)
class ContrastiveRankingBatch:
    status:str
    rankings:tuple
    source_calls:int
    source_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def batch_rank_current_contrastive(body,*,proof,requests,max_reads=4096):
    if type(proof)is not ContrastiveAtlasProof or type(requests)is not tuple or not 1<=len(requests)<=64 or any(type(r)is not ContrastiveRankRequest or type(r.candidates)is not tuple or not 1<=len(r.candidates)<=256 for r in requests):
        raise ValueError('bounded typed current ranking batch')
    if sum(len(r.candidates)+1 for r in requests)>4096:raise ValueError('aggregate ranking inventory cap')
    # Raw budget before any per-plan parse; support inventory counted once.
    raw=tuple(p for r in requests for p in (r.query,*r.candidates))
    if sum(len(p.packet)for p in raw)+sum(len(r.packet)for p in (*proof.fit,*proof.select)for r in (p.left,p.right))+sum(len(pk)for s in proof.specs for pk in s.packets)>16<<20:
        raise ValueError('aggregate explicit ranking batch raw cap')
    declared=set();seen={}
    for r in requests:
        scopes,pks=_prepare_rank(body,proof,r.query,r.candidates,max_reads);declared|=pks
        for scope in scopes:
            if scope.status!='ready':return ContrastiveRankingBatch(scope.status,(),0,0)
            for req,pk in scope.packets.items():
                e=(req.anchor,req.identity)
                if pk in seen and seen[pk]!=e:raise ValueError('contradictory canonical ranking expectation')
                seen[pk]=e
    if len(declared)>max_reads:return ContrastiveRankingBatch('insufficient_read_budget',(),0,0)
    pool=_CurrentFramePool(body,proof.namespace,declared)
    try:
        fit=_fit_proof(body,proof,max_reads);pool.guard()
        if fit.proof!=proof:return ContrastiveRankingBatch('stale_or_unqualified_model',(),fit.source_calls,fit.source_bytes)
        rankings=tuple(_rank_from_current(body,proof,r.query,r.candidates,max_reads,pool,fit)for r in requests)
        pool.guard()
        return ContrastiveRankingBatch('complete',rankings,fit.source_calls+pool.source_calls,fit.source_bytes+pool.source_bytes)
    finally:pool.close()
