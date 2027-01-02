"""Opt-in bounded chart union; same explicit rank plans and canonical source reads."""
from dataclasses import dataclass
from .observed_facet_bounds import FacetRequest
from .current_facet_scope import _CurrentFacetScope,_CurrentFramePool
from .current_contrastive_atlas import ContrastiveAtlasProof,_preflight,_fit_proof,_role,_rank_from_scopes
from .batch_current_contrastive import ContrastiveRankRequest,ContrastiveRankingBatch,batch_rank_current_contrastive

@dataclass(frozen=True)
class UnionRankingResult:
    batch:ContrastiveRankingBatch
    engine:str


def union_rank_current_contrastive(body,*,proof,requests,max_reads=4096):
    if type(proof)is not ContrastiveAtlasProof or type(requests)is not tuple or not 1<=len(requests)<=64 or any(type(r)is not ContrastiveRankRequest or type(r.candidates)is not tuple or not 1<=len(r.candidates)<=256 for r in requests):
        raise ValueError('bounded typed current ranking batch')
    raw=tuple(p for r in requests for p in (r.query,*r.candidates))
    if len(raw)>4096 or any(type(p)is not FacetRequest or type(p.packet)is not bytes for p in raw):raise ValueError('aggregate explicit ranking inventory cap')
    if sum(len(p.packet)for p in raw)+sum(len(r.packet)for p in (*proof.fit,*proof.select)for r in (p.left,p.right))+sum(len(pk)for s in proof.specs for pk in s.packets)>16<<20:raise ValueError('aggregate ranking batch raw cap')
    if any(len({p.anchor for p in r.candidates})!=len(r.candidates)for r in requests):raise ValueError('unique explicit candidate anchors')
    # Identical typed raw requests can be pooled. Aliases with same anchor
    # are not collapsed by this optimization.
    queries=tuple(dict.fromkeys(r.query for r in requests));targets=tuple(dict.fromkeys(p for r in requests for p in r.candidates))
    if any(len(v)>256 or len({p.anchor for p in v})!=len(v)for v in (queries,targets)):
        return UnionRankingResult(batch_rank_current_contrastive(body,proof=proof,requests=requests,max_reads=max_reads),'exact_legacy_fallback')
    paired,_,declared=_preflight(body,proof.namespace,proof.specs,proof.fit,proof.select,proof.mode,proof.regs,proof.maxiter,max_reads)
    anchors={p.left.anchor for p in paired};ids={p.left.identity for p in paired}
    if any(p.anchor in anchors or p.identity in ids for p in (*queries,*targets)):raise ValueError('ranking overlaps model support endpoints')
    scopes=(_CurrentFacetScope(body,proof.namespace,proof.specs[0],(),queries,max_reads),_CurrentFacetScope(body,proof.namespace,proof.specs[1],(),targets,max_reads))
    if _role(queries[0])!=_role(proof.fit[0].left)or _role(targets[0])!=_role(proof.fit[0].right):raise ValueError('query or target role changed')
    if any(s.status!='ready'for s in scopes):
        # Union budget/status can differ from per-plan cap before read; fall
        # back to the same legacy preflight and status.
        return UnionRankingResult(batch_rank_current_contrastive(body,proof=proof,requests=requests,max_reads=max_reads),'exact_legacy_fallback')
    declared|={pk for s in scopes for pk in s.packets.values()}
    if len(declared)>max_reads:return UnionRankingResult(ContrastiveRankingBatch('insufficient_read_budget',(),0,0),'union')
    pool=_CurrentFramePool(body,proof.namespace,declared)
    try:
        fit=_fit_proof(body,proof,max_reads);pool.guard()
        if fit.proof!=proof:return UnionRankingResult(ContrastiveRankingBatch('stale_or_unqualified_model',(),fit.source_calls,fit.source_bytes),'union')
        ss=_CurrentFacetScope(body,proof.namespace,proof.specs[0],(),queries,max_reads,pool);ts=_CurrentFacetScope(body,proof.namespace,proof.specs[1],(),targets,max_reads,pool)
        rankings=tuple(_rank_from_scopes(proof,r.query,r.candidates,ss,ts,pool,fit)for r in requests);pool.guard()
        return UnionRankingResult(ContrastiveRankingBatch('complete',rankings,fit.source_calls+pool.source_calls,fit.source_bytes+pool.source_bytes),'union')
    finally:pool.close()
