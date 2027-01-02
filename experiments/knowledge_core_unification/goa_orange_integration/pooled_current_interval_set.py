"""One exact current model support qualification for calibrated cell ranking."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from ..goa_orange.cross_space import _SIMPLEX
from .current_facet_scope import _CurrentFacetScope,_CurrentFramePool
from .observed_facet_bounds import FacetRequest
from .current_contrastive_atlas import _preflight,_fit_proof,_rank_from_scopes,_role
from .current_contrastive_set import CurrentSetProof,_requests,_derive
from .current_directed_cell_ranking import DirectedCellRow,DirectedCellRanking,_depths,_winners
from .current_interval_candidate_set import CurrentIntervalSet,lift_current_interval_set
from .interval_candidate_set import lift_candidate_set
from .directed_score_bounds import PreparedDirectedScore
from .fast_directed_score_bounds import fast_bounds
from .triangular_facet_geometry import triangular_envelope
from .triangular_facet_wire import encode_triangle_wire,decode_triangle_wire

@dataclass(frozen=True)
class PooledIntervalResult:
    result:CurrentIntervalSet
    engine:str

def _held_cells(r,query,candidates,depths,engine,exact_anchors,ss,ts,pool,fit):
    """Same G111 v2 numeric rank over already-current shared scopes."""
    visited=[]
    def out(status,query_source=None,rows=(),winner=None,possible=(),box=None,binding=None,logical=0,wire=0,exact=0):
        keys=set(visited);size=sum(len(pk)+pool.frames[pk][2]for pk in keys)
        return DirectedCellRanking(status,query_source,rows,winner,possible,box,binding,fit.source_calls+len(keys),fit.source_bytes+size,logical,wire,exact)
    support_groups={pin[2]for _,_,p,q in r.support for pin in (*p.pins,*q.pins)}
    p,why,px=ss.current(query);visited.append(ss.packets[query])
    if why is not None or not np.isfinite(p).all():return out('unqualified_query',px)
    if support_groups&{pin[2]for pin in px.pins}:return out('query_witness_group_overlap',px)
    xm,xs,ym,ys=map(np.asarray,r.normalization);x=((p@_SIMPLEX).ravel()-xm)/xs
    prepared=PreparedDirectedScore(r.model,x,ym,ys)
    rows=[];cells=[];indexes=[];values=[];exact_ids=[];logical=0;wb=0
    for candidate,depth in zip(candidates,depths,strict=True):
        q,why,py=ts.current(candidate);visited.append(ts.packets[candidate])
        status=why or 'numeric_interval_only'
        if why is None and support_groups&{pin[2]for pin in py.pins}:status='candidate_witness_group_overlap'
        if status!='numeric_interval_only':
            rows.append(DirectedCellRow(candidate.anchor,candidate.identity,status,py,(),(),None,None,None,None,None,None));continue
        known=np.isfinite(q).all(-1);k=np.where(known,np.asarray(depth,dtype=np.int64),0)
        cell=triangular_envelope(q,k,engine='vectorized');wire=encode_triangle_wire(cell);frozen=decode_triangle_wire(wire,engine='vectorized')
        if frozen!=cell:raise ValueError('cell wire parity')
        logical+=cell.logical_bits;wb+=len(wire);cells.append(frozen);indexes.append(len(rows))
        if candidate.anchor in exact_anchors and known.all():
            values.append(((q@_SIMPLEX).ravel()-ym)/ys);exact_ids.append(len(rows))
        rows.append(DirectedCellRow(candidate.anchor,candidate.identity,status,py,tuple(map(int,k)),tuple(map(bool,known)),wire,None,None,None,None,None))
    if cells:
        if engine=='fast':
            z=fast_bounds(prepared,tuple(cells));bounds=zip(z.lower,z.upper,z.box_lower,z.box_upper,strict=True)
        else:
            z=tuple(prepared.bounds(c)for c in cells);bounds=((v.lower,v.upper,v.box_lower,v.box_upper)for v in z)
        for i,(l,h,bl,bh)in zip(indexes,bounds,strict=True):
            v=rows[i];rows[i]=DirectedCellRow(v.anchor,v.identity,v.status,v.source,v.depths,v.known_facets,v.cell_packet,l,h,bl,bh,None)
    if values:
        exact=r.model.score(x[None,:],np.stack(values),source_view=r.specs[0].key,target_view=r.specs[1].key)[0]
        for i,v in zip(exact_ids,exact,strict=True):
            z=rows[i];v=float(v)
            if not z.lower<=v<=z.upper:raise ValueError('exact source score outside cell interval')
            rows[i]=DirectedCellRow(z.anchor,z.identity,'exact_numeric_score_only',z.source,z.depths,z.known_facets,z.cell_packet,v,v,v,v,v)
    winner,possible=_winners(rows);bw,_=_winners(rows,box=True)
    binding=sha256(encode(dict(version='goa.current-directed-cell-rank.v2',model=r.binding_sha,query=ss.ref_wire(query),query_frame=px.frame_sha,
          engine=engine,requested_depths=depths,exact_anchors=exact_anchors,rows=tuple((z.anchor,z.identity,z.status,z.source.frame_sha,z.source.pins,z.source.role,z.depths,z.known_facets,
          sha256(z.cell_packet).hexdigest()if z.cell_packet else None,z.lower,z.upper,z.box_lower,z.box_upper,z.exact_score)for z in rows),winner=winner,possible=possible,box=bw))).hexdigest()
    pool.guard()
    return out('numeric_cell_ranking_only'if all(z.lower is not None for z in rows)else'partial_numeric_cell_ranking_only',px,tuple(rows),winner,possible,bw,binding,logical,wb,len(exact_ids))

def _prepare_calibrated_union(body,proof,query,candidates,query_group,max_reads):
    if type(proof)is not CurrentSetProof or type(query_group)is not int or not 0<=query_group<2**31or type(max_reads)is not int or not 1<=max_reads<=4096:raise ValueError('typed current finite-set query and read quota')
    r=proof.orientation;req=_requests(r,proof.residual)
    if query_group in {p.group for p in (*r.fit,*r.select,*proof.residual)}:raise ValueError('query calibration group overlap')
    if type(candidates)is not tuple or not 1<=len(candidates)<=256 or any(type(p)is not FacetRequest or type(p.packet)is not bytes for p in (query,*candidates))or len({p.anchor for p in candidates})!=len(candidates):raise ValueError('explicit bounded held inventory')
    residual_anchors={p.left.anchor for p in proof.residual};residual_ids={p.left.identity for p in proof.residual}
    if any(p.anchor in residual_anchors or p.identity in residual_ids for p in (query,*candidates)):raise ValueError('query/calibration endpoint overlap')
    raw=tuple(p for z in req for p in (z.query,*z.candidates))+(query,*candidates)
    if len(raw)>4096 or sum(len(p.packet)for p in raw)+sum(len(q.packet)for p in (*r.fit,*r.select)for q in (p.left,p.right))+sum(len(pk)for s in r.specs for pk in s.packets)>16<<20:raise ValueError('aggregate current interval request cap')
    queries=tuple(dict.fromkeys((*tuple(z.query for z in req),query)));targets=tuple(dict.fromkeys((*tuple(p for z in req for p in z.candidates),*candidates)))
    if any(len(v)>256 or len({p.anchor for p in v})!=len(v)for v in (queries,targets)):
        return None
    paired,_,declared=_preflight(body,r.namespace,r.specs,r.fit,r.select,r.mode,r.regs,r.maxiter,max_reads)
    anchors={p.left.anchor for p in paired};ids={p.left.identity for p in paired}
    if any(p.anchor in anchors or p.identity in ids for p in (*queries,*targets)):raise ValueError('ranking overlaps model support endpoints')
    scopes=(_CurrentFacetScope(body,r.namespace,r.specs[0],(),queries,max_reads),_CurrentFacetScope(body,r.namespace,r.specs[1],(),targets,max_reads))
    if _role(queries[0])!=_role(r.fit[0].left)or _role(targets[0])!=_role(r.fit[0].right):raise ValueError('query or target role changed')
    if any(s.status!='ready'for s in scopes):
        return None
    declared|={pk for s in scopes for pk in s.packets.values()}
    return req,queries,targets,declared

def pooled_lift_current_interval_set(body,*,proof,query,candidates,query_group,depths,engine='fast',exact_anchors=(),max_reads=4096):
    if engine not in ('fast','rational')or type(proof)is not CurrentSetProof:raise ValueError('explicit typed current cell policy')
    r=proof.orientation;_depths(r,candidates,depths)
    if type(exact_anchors)is not tuple or len(set(exact_anchors))!=len(exact_anchors)or any(z not in {p.anchor for p in candidates}for z in exact_anchors):raise ValueError('explicit exact readback policy')
    prepared=_prepare_calibrated_union(body,proof,query,candidates,query_group,max_reads)
    if prepared is None:return PooledIntervalResult(lift_current_interval_set(body,proof=proof,query=query,candidates=candidates,query_group=query_group,depths=depths,engine=engine,exact_anchors=exact_anchors,max_reads=max_reads),'exact_baseline_fallback')
    req,queries,targets,declared=prepared
    if len(declared)>max_reads:return PooledIntervalResult(CurrentIntervalSet('insufficient_read_budget',(),(),False,None,None,None,0,0),'pooled')
    pool=_CurrentFramePool(body,r.namespace,declared)
    try:
        fit=_fit_proof(body,r,max_reads);pool.guard()
        def out(status,possible=(),certain=(),exact=False,rank=None,p_sha=None,bind=None):
            return PooledIntervalResult(CurrentIntervalSet(status,possible,certain,exact,rank,p_sha,bind,fit.source_calls+pool.source_calls,fit.source_bytes+pool.source_bytes),'pooled')
        if fit.proof!=r:return out('stale_or_unqualified_residual')
        ss=_CurrentFacetScope(body,r.namespace,r.specs[0],(),queries,max_reads,pool);ts=_CurrentFacetScope(body,r.namespace,r.specs[1],(),targets,max_reads,pool)
        rankings=tuple(_rank_from_scopes(r,z.query,z.candidates,ss,ts,pool,fit)for z in req)
        _,current=_derive(r,proof.residual,rankings,proof.calibration.mode,proof.calibration.risk)
        if current!=proof:return out('stale_or_unqualified_residual')
        rank=_held_cells(r,query,candidates,depths,engine,exact_anchors,ss,ts,pool,fit)
        if not rank.query or not rank.rows:return out(rank.status,rank=rank)
        source_groups={pin[2]for s in (rank.query,*(v.source for v in rank.rows))for pin in s.pins}
        if source_groups&set(g for row in proof.residual_sources for g in row):return out('query_residual_witness_overlap',rank=rank)
        numeric=lift_candidate_set(proof.calibration,candidates=tuple(z.anchor for z in rank.rows),lower=tuple(z.lower for z in rank.rows),upper=tuple(z.upper for z in rank.rows))
        bind=sha256(encode(dict(version='goa.current-interval-set.v1',cal=proof.binding_sha,held=rank.binding_sha,group=query_group,possible=numeric.possible,guaranteed_numeric_inclusion=numeric.guaranteed_numeric_inclusion,exact_numeric_set=numeric.exact_numeric_set))).hexdigest()
        pool.guard();return out(numeric.status,numeric.possible,numeric.guaranteed_numeric_inclusion,numeric.exact_numeric_set,rank,proof.binding_sha,bind)
    finally:pool.close()
