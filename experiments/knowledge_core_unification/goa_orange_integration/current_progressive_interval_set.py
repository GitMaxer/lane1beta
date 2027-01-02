"""One private source-current epoch for calibrated progressive numeric sets."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from ..goa_orange.cross_space import _SIMPLEX
from .current_facet_scope import _CurrentFacetScope,_CurrentFramePool
from .current_contrastive_set import CurrentSetProof,_derive
from .current_contrastive_atlas import _fit_proof,_rank_from_scopes
from .pooled_current_interval_set import _prepare_calibrated_union
from .current_progressive_directed import ProgressiveCurrentRow
from .directed_score_bounds import PreparedDirectedScore
from .progressive_interval_set import progressive_calibrated_read
from .triangular_facet_geometry import TriangleEnvelope
from .triangular_facet_wire import encode_triangle_wire

@dataclass(frozen=True)
class CurrentProgressiveIntervalSet:
    status:str
    query:object
    rows:tuple
    numeric_inventory:tuple
    possible:tuple
    guaranteed_numeric_inclusion:tuple
    exact_numeric_set:bool
    proof_sha:str|None
    binding_sha:str|None
    source_calls:int
    source_bytes:int
    logical_cell_bits:int
    cell_wire_bytes:int
    round_wire:bytes
    evaluations:int
    rounds:int
    exchangeability_verified:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def progressive_current_interval_set(body,*,proof,query,candidates,query_group,budget_bits,policy='adaptive',round_width=8,max_depth=16,stop_when_converged=True,max_reads=4096):
    if type(proof)is not CurrentSetProof or policy not in ('adaptive','fixed_uniform','fixed_query')or type(round_width)is not int or not 1<=round_width<=64 or type(max_depth)is not int or not 1<=max_depth<=16 or type(stop_when_converged)is not bool:
        raise ValueError('explicit bounded calibrated current progressive policy')
    r=proof.orientation;d=len(r.specs[1].labels)
    if type(candidates)is not tuple or type(budget_bits)is not int or not 0<=budget_bits<=len(candidates)*d*2*max_depth:raise ValueError('bounded candidate cell quota')
    prepared=_prepare_calibrated_union(body,proof,query,candidates,query_group,max_reads)
    def preliminary(status):return CurrentProgressiveIntervalSet(status,None,(),(),(),(),False,None,None,0,0,0,0,b'',0,0)
    # This explicit research adapter requires a bounded unambiguous chart union.
    if prepared is None:return preliminary('union_scope_refused')
    residual,queries,targets,declared=prepared
    if len(declared)>max_reads:return preliminary('insufficient_read_budget')
    pool=_CurrentFramePool(body,r.namespace,declared)
    try:
        fit=_fit_proof(body,r,max_reads);pool.guard()
        def out(status,query_source=None,rows=(),inventory=(),possible=(),certain=(),exact=False,psha=None,binding=None,logical=0,wire=0,trace=b'',evals=0,rounds=0):
            return CurrentProgressiveIntervalSet(status,query_source,rows,inventory,possible,certain,exact,psha,binding,fit.source_calls+pool.source_calls,fit.source_bytes+pool.source_bytes,logical,wire,trace,evals,rounds)
        if fit.proof!=r:return out('stale_or_unqualified_residual')
        ss=_CurrentFacetScope(body,r.namespace,r.specs[0],(),queries,max_reads,pool);ts=_CurrentFacetScope(body,r.namespace,r.specs[1],(),targets,max_reads,pool)
        rankings=tuple(_rank_from_scopes(r,z.query,z.candidates,ss,ts,pool,fit)for z in residual)
        _,current=_derive(r,proof.residual,rankings,proof.calibration.mode,proof.calibration.risk)
        if current!=proof:return out('stale_or_unqualified_residual')
        return _progressive_from_scopes(proof,query,candidates,query_group,budget_bits,policy,round_width,max_depth,stop_when_converged,ss,ts,pool,out)
    finally:pool.close()

def _progressive_from_scopes(proof,query,candidates,query_group,budget_bits,policy,round_width,max_depth,stop_when_converged,ss,ts,pool,out):
    r=proof.orientation
    support_groups={pin[2]for _,_,p,q in r.support for pin in (*p.pins,*q.pins)}
    support_groups|=set(g for row in proof.residual_sources for g in row)
    p,why,px=ss.current(query)
    if why is not None or not np.isfinite(p).all():return out('unqualified_query',px)
    if support_groups&{pin[2]for pin in px.pins}:return out('query_witness_group_overlap',px)
    xm,xs,ym,ys=map(np.asarray,r.normalization);x=((p@_SIMPLEX).ravel()-xm)/xs;score=PreparedDirectedScore(r.model,x,ym,ys)
    rows=[];points=[];indexes=[]
    for candidate in candidates:
        q,why,py=ts.current(candidate)
        status=why or 'numeric_interval_only'
        if why is None and support_groups&{pin[2]for pin in py.pins}:status='candidate_witness_group_overlap'
        if status=='numeric_interval_only':
            points.append(q);indexes.append(len(rows))
        rows.append(ProgressiveCurrentRow(candidate.anchor,candidate.identity,status,py,(),tuple(map(bool,np.isfinite(q).all(-1)))if status=='numeric_interval_only'else (),None,None,None))
    inventory=tuple(rows[i].anchor for i in indexes)
    if len(indexes)!=len(rows):
        allc=tuple(z.anchor for z in rows)
        # Do not attempt to claim a numeric calibrated set over an
        # unqualified relation. Current proof and source rows preserved.
        bind=sha256(encode(dict(version='goa.current-progressive-interval-set.v1',cal=proof.binding_sha,group=query_group,query_frame=px.frame_sha,
            query=ss.ref_wire(query),policy=policy,budget_bits=budget_bits,round_width=round_width,max_depth=max_depth,stop_when_converged=stop_when_converged,
            rows=tuple((z.anchor,z.identity,z.status,z.source.frame_sha,z.source.pins,z.source.role,z.known_facets)for z in rows),inventory=inventory,possible=allc,guaranteed=(),exact=False))).hexdigest()
        pool.guard();return out('unresolved_candidate_inventory',px,tuple(rows),inventory,allc,(),False,proof.binding_sha,bind)
    v=progressive_calibrated_read(score,proof.calibration,candidates=inventory,points=np.stack(points),budget_bits=budget_bits,policy=policy,round_width=round_width,max_depth=max_depth,stop_when_converged=stop_when_converged)
    for i,z in enumerate(rows):
        cell=TriangleEnvelope(v.depths[i],v.codes[i],engine='vectorized');packet=encode_triangle_wire(cell)
        rows[i]=ProgressiveCurrentRow(z.anchor,z.identity,z.status,z.source,v.depths[i],z.known_facets,packet,v.lower[i],v.upper[i])
    bind=sha256(encode(dict(version='goa.current-progressive-interval-set.v1',cal=proof.binding_sha,group=query_group,query_frame=px.frame_sha,query=ss.ref_wire(query),
          policy=policy,budget_bits=budget_bits,round_width=round_width,max_depth=max_depth,stop_when_converged=stop_when_converged,
          rows=tuple((z.anchor,z.identity,z.status,z.source.frame_sha,z.source.pins,z.source.role,z.known_facets,z.depths,sha256(z.cell_packet).hexdigest(),z.lower,z.upper)for z in rows),
          inventory=inventory,trace_sha=sha256(v.round_wire).hexdigest(),logical=v.logical_bits,wire_bytes=v.final_wire_bytes,possible=v.possible,guaranteed=v.guaranteed_numeric_inclusion,exact=v.exact_numeric_set))).hexdigest()
    pool.guard()
    return out(v.status,px,tuple(rows),inventory,v.possible,v.guaranteed_numeric_inclusion,v.exact_numeric_set,proof.binding_sha,bind,v.logical_bits,v.final_wire_bytes,v.round_wire,v.evaluations,v.rounds)
