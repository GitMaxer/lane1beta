"""Actual source-current producer for local progressive numeric task geometry."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from ..goa_orange.cross_space import _SIMPLEX
from .current_facet_scope import _CurrentFacetScope,_CurrentFramePool
from .current_contrastive_atlas import ContrastiveAtlasProof,_prepare_rank,_fit_proof
from .directed_score_bounds import PreparedDirectedScore
from .triangular_facet_geometry import TriangleEnvelope
from .triangular_facet_wire import encode_triangle_wire
from .progressive_directed_cells import progressive_directed_read
from .round_progressive_directed import round_progressive_read

@dataclass(frozen=True)
class ProgressiveCurrentRow:
    anchor:str
    identity:str
    status:str
    source:object
    depths:tuple
    known_facets:tuple
    cell_packet:bytes|None
    lower:float|None
    upper:float|None

@dataclass(frozen=True)
class ProgressiveCurrentRank:
    status:str
    query:object
    rows:tuple
    numeric_inventory:tuple
    numeric_winner:str|None
    possible:tuple
    binding_sha:str|None
    source_calls:int
    source_bytes:int
    logical_cell_bits:int
    cell_wire_bytes:int
    refinement_records:bytes
    evaluations:int
    rounds:int
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def rank_current_progressive_directed(body,*,proof,query,candidates,budget_bits,policy='adaptive',engine='round',round_width=8,max_depth=16,stop_when_certified=True,max_reads=4096):
    if type(proof)is not ContrastiveAtlasProof or policy not in ('adaptive','fixed_uniform','fixed_query')or engine not in ('round','step')or type(round_width)is not int or not 1<=round_width<=64 or type(max_depth)is not int or not 1<=max_depth<=16 or type(stop_when_certified)is not bool:
        raise ValueError('explicit bounded current progressive ranking policy')
    scopes,declared=_prepare_rank(body,proof,query,candidates,max_reads);d=len(proof.specs[1].labels)
    if type(budget_bits)is not int or not 0<=budget_bits<=len(candidates)*d*2*max_depth:raise ValueError('bounded declared cell quota')
    def preliminary(status):return ProgressiveCurrentRank(status,None,(),(),None,(),None,0,0,0,0,b'',0,0)
    if len(declared)>max_reads:return preliminary('insufficient_read_budget')
    if any(s.status!='ready'for s in scopes):return preliminary(next(s.status for s in scopes if s.status!='ready'))
    pool=_CurrentFramePool(body,proof.namespace,declared)
    try:
        fit=_fit_proof(body,proof,max_reads);pool.guard()
        def out(status,query_source=None,rows=(),inventory=(),winner=None,possible=(),binding=None,logical=0,wire=0,trace=b'',evals=0,rounds=0):
            return ProgressiveCurrentRank(status,query_source,rows,inventory,winner,possible,binding,fit.source_calls+pool.source_calls,fit.source_bytes+pool.source_bytes,logical,wire,trace,evals,rounds)
        if fit.proof!=proof:return out('stale_or_unqualified_model')
        ss=_CurrentFacetScope(body,proof.namespace,proof.specs[0],(),(query,),max_reads,pool);ts=_CurrentFacetScope(body,proof.namespace,proof.specs[1],(),candidates,max_reads,pool)
        support_groups={pin[2]for _,_,p,q in proof.support for pin in (*p.pins,*q.pins)}
        p,why,px=ss.current(query)
        if why is not None or not np.isfinite(p).all():return out('unqualified_query',px)
        if support_groups&{pin[2]for pin in px.pins}:return out('query_witness_group_overlap',px)
        xm,xs,ym,ys=map(np.asarray,proof.normalization);x=((p@_SIMPLEX).ravel()-xm)/xs
        prepared=PreparedDirectedScore(proof.model,x,ym,ys)
        rows=[];indexes=[];points=[]
        for candidate in candidates:
            q,why,py=ts.current(candidate)
            status=why or 'numeric_interval_only'
            if why is None and support_groups&{pin[2]for pin in py.pins}:status='candidate_witness_group_overlap'
            if status=='numeric_interval_only':
                points.append(q);indexes.append(len(rows))
            rows.append(ProgressiveCurrentRow(candidate.anchor,candidate.identity,status,py,(),tuple(map(bool,np.isfinite(q).all(-1)))if status=='numeric_interval_only'else (),None,None,None))
        inventory=tuple(rows[i].anchor for i in indexes);winner=None;trace=b'';logical=wire=evals=rounds=0
        if indexes:
            cap=min(budget_bits,2*len(indexes)*d*max_depth)
            if engine=='round':
                v=round_progressive_read(prepared,np.stack(points),budget_bits=cap,policy=policy,round_width=round_width,max_depth=max_depth,stop_when_certified=stop_when_certified)
                trace=v.round_wire;rounds=v.rounds
            else:
                v=progressive_directed_read(prepared,np.stack(points),budget_bits=cap,policy=policy,max_depth=max_depth,stop_when_certified=stop_when_certified)
                trace=v.refinement_records;rounds=len(trace)//5
            for j,i in enumerate(indexes):
                r=rows[i];cell=TriangleEnvelope(v.depths[j],v.codes[j],engine='vectorized');packet=encode_triangle_wire(cell)
                rows[i]=ProgressiveCurrentRow(r.anchor,r.identity,r.status,r.source,v.depths[j],r.known_facets,packet,v.lower[j],v.upper[j])
            numeric_possible={inventory[i]for i in v.possible}
            possible=tuple(r.anchor for r in rows if r.lower is None or r.anchor in numeric_possible)
            if len(indexes)==len(rows)and v.winner is not None:winner=inventory[v.winner]
            logical=v.logical_bits;wire=v.final_wire_bytes;evals=v.evaluations
        else:possible=tuple(r.anchor for r in rows)
        binding=sha256(encode(dict(version='goa.current-progressive-directed-rank.v2',model=proof.binding_sha,query=ss.ref_wire(query),query_frame=px.frame_sha,
          budget_bits=budget_bits,policy=policy,engine=engine,round_width=round_width,max_depth=max_depth,stop_when_certified=stop_when_certified,
          rows=tuple((r.anchor,r.identity,r.status,r.source.frame_sha,r.source.pins,r.source.role,r.depths,r.known_facets,
          sha256(r.cell_packet).hexdigest()if r.cell_packet else None,r.lower,r.upper)for r in rows),
          inventory=inventory,trace_sha=sha256(trace).hexdigest(),logical=logical,wire_bytes=wire,winner=winner,possible=possible))).hexdigest()
        pool.guard()
        return out('numeric_progressive_ranking_only'if len(indexes)==len(rows)else'partial_numeric_progressive_ranking_only',
                   px,tuple(rows),inventory,winner,possible,binding,logical,wire,trace,evals,rounds)
    finally:pool.close()
