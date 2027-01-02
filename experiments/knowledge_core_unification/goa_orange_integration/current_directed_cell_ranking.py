"""Actual source-current bounded local contrastive score ranking; advisory only."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from ..goa_orange.cross_space import _SIMPLEX
from .current_facet_scope import _CurrentFacetScope,_CurrentFramePool
from .current_contrastive_atlas import ContrastiveAtlasProof,_prepare_rank,_fit_proof
from .triangular_facet_geometry import triangular_envelope
from .triangular_facet_wire import encode_triangle_wire,decode_triangle_wire
from .directed_score_bounds import PreparedDirectedScore
from .fast_directed_score_bounds import fast_bounds

@dataclass(frozen=True)
class DirectedCellRow:
    anchor:str
    identity:str
    status:str
    source:object
    depths:tuple
    known_facets:tuple
    cell_packet:bytes|None
    lower:float|None
    upper:float|None
    box_lower:float|None
    box_upper:float|None
    exact_score:float|None

@dataclass(frozen=True)
class DirectedCellRanking:
    status:str
    query:object
    rows:tuple
    numeric_winner:str|None
    possible:tuple
    box_winner:str|None
    binding_sha:str|None
    source_calls:int
    source_bytes:int
    logical_cell_bits:int
    cell_wire_bytes:int
    exact_local_scores:int
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def _depths(proof,candidates,depths):
    d=len(proof.specs[1].labels)
    if type(depths)is not tuple or len(depths)!=len(candidates)or any(type(k)is not tuple or len(k)!=d or any(type(v)is not int or not 0<=v<=16 for v in k)for k in depths):
        raise ValueError('explicit bounded per-candidate per-facet depths')
    return depths

def _winners(rows,box=False):
    valid=[r for r in rows if r.lower is not None]
    if not valid:return None,tuple(r.anchor for r in rows)
    lk='box_lower'if box else'lower';uk='box_upper'if box else'upper'
    best=min(valid,key=lambda r:(getattr(r,uk),r.anchor));bound=getattr(best,uk)
    possible=tuple(r.anchor for r in rows if r.lower is None or getattr(r,lk)<=bound)
    # A refused/missing actual candidate relation cannot be pruned.
    win=best.anchor if len(valid)==len(rows)and all(r.anchor==best.anchor or bound<getattr(r,lk)for r in valid)else None
    return win,possible

def rank_current_directed_cells(body,*,proof,query,candidates,depths,engine='fast',exact_anchors=(),max_reads=4096):
    if type(proof)is not ContrastiveAtlasProof or engine not in ('fast','rational')or type(exact_anchors)is not tuple or len(set(exact_anchors))!=len(exact_anchors):
        raise ValueError('explicit typed cell ranking policy')
    scopes,declared=_prepare_rank(body,proof,query,candidates,max_reads);_depths(proof,candidates,depths)
    if any(z not in {r.anchor for r in candidates}for z in exact_anchors):raise ValueError('exact local readback outside candidate inventory')
    if len(declared)>max_reads:return DirectedCellRanking('insufficient_read_budget',None,(),None,(),None,None,0,0,0,0,0)
    if any(s.status!='ready'for s in scopes):return DirectedCellRanking(next(s.status for s in scopes if s.status!='ready'),None,(),None,(),None,None,0,0,0,0,0)
    pool=_CurrentFramePool(body,proof.namespace,declared)
    try:
        fit=_fit_proof(body,proof,max_reads);pool.guard()
        def out(status,query_source=None,rows=(),winner=None,possible=(),box=None,binding=None,logical=0,wire=0,exact=0):
            return DirectedCellRanking(status,query_source,rows,winner,possible,box,binding,fit.source_calls+pool.source_calls,fit.source_bytes+pool.source_bytes,logical,wire,exact)
        if fit.proof!=proof:return out('stale_or_unqualified_model')
        ss=_CurrentFacetScope(body,proof.namespace,proof.specs[0],(),(query,),max_reads,pool);ts=_CurrentFacetScope(body,proof.namespace,proof.specs[1],(),candidates,max_reads,pool)
        support_groups={pin[2]for _,_,p,q in proof.support for pin in (*p.pins,*q.pins)}
        p,why,px=ss.current(query)
        if why is not None or not np.isfinite(p).all():return out('unqualified_query',px)
        if support_groups&{pin[2]for pin in px.pins}:return out('query_witness_group_overlap',px)
        xm,xs,ym,ys=map(np.asarray,proof.normalization);x=((p@_SIMPLEX).ravel()-xm)/xs
        prepared=PreparedDirectedScore(proof.model,x,ym,ys)
        rows=[];cells=[];indexes=[];values=[];exact_ids=[];logical=0;wb=0
        for candidate,depth in zip(candidates,depths,strict=True):
            q,why,py=ts.current(candidate)
            status=why or 'numeric_interval_only'
            if why is None and support_groups&{pin[2]for pin in py.pins}:status='candidate_witness_group_overlap'
            if status!='numeric_interval_only':
                rows.append(DirectedCellRow(candidate.anchor,candidate.identity,status,py,(),(),None,None,None,None,None,None));continue
            known=np.isfinite(q).all(-1);k=np.where(known,np.asarray(depth,dtype=np.int64),0)
            cell=triangular_envelope(q,k,engine='vectorized');wire=encode_triangle_wire(cell);frozen=decode_triangle_wire(wire,engine='vectorized')
            if frozen!=cell:raise ValueError('cell wire parity')
            logical+=cell.logical_bits;wb+=len(wire)
            cells.append(frozen);indexes.append(len(rows))
            if candidate.anchor in exact_anchors and known.all():
                values.append(((q@_SIMPLEX).ravel()-ym)/ys);exact_ids.append(len(rows))
            rows.append(DirectedCellRow(candidate.anchor,candidate.identity,status,py,tuple(map(int,k)),tuple(map(bool,known)),wire,None,None,None,None,None))
        if cells:
            if engine=='fast':
                z=fast_bounds(prepared,tuple(cells));bounds=zip(z.lower,z.upper,z.box_lower,z.box_upper,strict=True)
            else:
                z=tuple(prepared.bounds(c)for c in cells);bounds=((v.lower,v.upper,v.box_lower,v.box_upper)for v in z)
            for i,(l,h,bl,bh)in zip(indexes,bounds,strict=True):
                r=rows[i];rows[i]=DirectedCellRow(r.anchor,r.identity,r.status,r.source,r.depths,r.known_facets,r.cell_packet,l,h,bl,bh,None)
        if values:
            exact=proof.model.score(x[None,:],np.stack(values),source_view=proof.specs[0].key,target_view=proof.specs[1].key)[0]
            for i,v in zip(exact_ids,exact,strict=True):
                r=rows[i];v=float(v)
                if not r.lower<=v<=r.upper:raise ValueError('exact source score outside cell interval')
                rows[i]=DirectedCellRow(r.anchor,r.identity,'exact_numeric_score_only',r.source,r.depths,r.known_facets,r.cell_packet,v,v,v,v,v)
        winner,possible=_winners(rows);bw,_=_winners(rows,box=True)
        binding=sha256(encode(dict(version='goa.current-directed-cell-rank.v2',model=proof.binding_sha,query=ss.ref_wire(query),query_frame=px.frame_sha,
          engine=engine,requested_depths=depths,exact_anchors=exact_anchors,rows=tuple((r.anchor,r.identity,r.status,r.source.frame_sha,r.source.pins,r.source.role,r.depths,r.known_facets,
          sha256(r.cell_packet).hexdigest()if r.cell_packet else None,r.lower,r.upper,r.box_lower,r.box_upper,r.exact_score)for r in rows),winner=winner,possible=possible,box=bw))).hexdigest()
        pool.guard()
        return out('numeric_cell_ranking_only'if all(r.lower is not None for r in rows)else'partial_numeric_cell_ranking_only',px,tuple(rows),winner,possible,bw,binding,logical,wb,len(exact_ids))
    finally:pool.close()
