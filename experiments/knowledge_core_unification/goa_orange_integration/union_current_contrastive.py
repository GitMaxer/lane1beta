"""Opt-in bounded chart union; same explicit rank plans and canonical source reads."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from ..goa_orange.cross_space import _SIMPLEX
from .observed_facet_bounds import FacetRequest
from .current_facet_scope import _CurrentFacetScope,_CurrentFramePool
from .current_contrastive_atlas import ContrastiveAtlasProof,ContrastiveRanking,ContrastiveRow,_preflight,_fit_proof,_role
from .batch_current_contrastive import ContrastiveRankRequest,ContrastiveRankingBatch,batch_rank_current_contrastive

@dataclass(frozen=True)
class UnionRankingResult:
    batch:ContrastiveRankingBatch
    engine:str

def _rank_prepared(r,query,candidates,ss,ts,pool,fit):
    """Same G102 numeric row construction, explicit per-plan touched packets."""
    visited=[]
    def out(status,query_source=None,rows=(),order=(),matches=(),binding=None):
        keys=set(visited)
        # Frames and actual serialized bytes retained only by this private pool.
        size=sum(len(pk)+pool.frames[pk][2]for pk in keys)
        return ContrastiveRanking(status,query_source,rows,order,matches,binding,fit.source_calls+len(keys),fit.source_bytes+size)
    support_groups={pin[2]for _,_,p,q in r.support for pin in (*p.pins,*q.pins)}
    p,why,px=ss.current(query);visited.append(ss.packets[query])
    if why is not None or not np.isfinite(p).all():return out('unqualified_query',px)
    if support_groups&{pin[2]for pin in px.pins}:return out('query_witness_group_overlap',px)
    xm,xs,ym,ys=map(np.asarray,r.normalization);x=((p@_SIMPLEX).ravel()-xm)/xs
    rows=[];values=[];indexes=[]
    for candidate in candidates:
        q,why,py=ts.current(candidate);visited.append(ts.packets[candidate])
        status=why or 'numeric_candidate'
        if why is None:
            if not np.isfinite(q).all():status='missing_candidate_facet'
            elif support_groups&{pin[2]for pin in py.pins}:status='candidate_witness_group_overlap'
        if status=='numeric_candidate':
            values.append(((q@_SIMPLEX).ravel()-ym)/ys);indexes.append(len(rows))
        rows.append(ContrastiveRow(candidate.anchor,candidate.identity,status,None,py))
    if values:
        d=r.model.score(x[None,:],np.stack(values),source_view=r.specs[0].key,target_view=r.specs[1].key)[0]
        for i,v in zip(indexes,d,strict=True):
            z=rows[i];rows[i]=ContrastiveRow(z.anchor,z.identity,z.status,float(v),z.source)
    order=tuple(z.anchor for z in sorted((z for z in rows if z.distance is not None),key=lambda z:(z.distance,z.anchor)))
    matches=tuple(z.anchor for z in rows if z.status=='numeric_candidate' and z.identity==query.identity)
    bind=sha256(encode(dict(version='goa.current-contrastive-ranking.v1',model=r.binding_sha,query=ss.ref_wire(query),query_frame=px.frame_sha,
        rows=tuple((z.anchor,z.identity,z.status,z.distance,z.source.frame_sha,z.source.pins,z.source.role)for z in rows),order=order,identity_matches=matches))).hexdigest()
    pool.guard()
    return out('numeric_ranking_only'if len(order)==len(rows)else'partial_numeric_ranking_only',px,tuple(rows),order,matches,bind)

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
        rankings=tuple(_rank_prepared(proof,r.query,r.candidates,ss,ts,pool,fit)for r in requests);pool.guard()
        return UnionRankingResult(ContrastiveRankingBatch('complete',rankings,fit.source_calls+pool.source_calls,fit.source_bytes+pool.source_bytes),'union')
    finally:pool.close()
