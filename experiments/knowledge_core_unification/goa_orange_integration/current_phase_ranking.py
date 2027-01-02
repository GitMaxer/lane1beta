"""Current explicit source phase ranking with conservative partial candidates."""
from dataclasses import dataclass,field,replace
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from ..goa_orange.cross_space import _SIMPLEX
from .current_facet_scope import _CurrentFacetScope
from .current_phase_image import PhaseBasis,phase_image
from .triangular_facet_geometry import triangular_envelope
from .triangular_facet_wire import encode_triangle_wire
from .phase_fractional_geometry import fractional_lifted_arc,_ratio
from .phase_arc_geometry import exact_phase,resonance_bounds,TAU

@dataclass(frozen=True)
class RankedPhaseCandidate:
    anchor:str
    identity:str
    source:object
    reason:str
    cell_packet:bytes|None
    actual_depths:tuple
    logical_bits:int
    lower:float|None
    upper:float|None
    exact_score:float|None
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class CurrentPhaseRank:
    namespace:str
    recipe_sha:str
    model_sha:str|None
    decision_sha:str|None
    status:str
    query_source:object
    rows:tuple
    possible:tuple
    certified_prefix:tuple
    exact_topk:tuple
    source_calls:int
    source_inspected:int
    source_bytes:int
    coordinate_wire_bytes:int
    logical_bits:int
    exact_score_evals:int
    execution_permitted:bool=field(default=False,init=False)

def _rank_preflight(body,namespace,spec,query,candidates,basis,depths,ratio,k,missing,refine_exact,max_exact_rows,max_reads,_pool=None):
    if type(basis)is not PhaseBasis or basis.matrix.shape[1]!=2*len(spec.labels):raise ValueError('compatible explicit phase basis')
    if type(candidates)is not tuple or not 1<=len(candidates)<=256 or type(k)is not int or not 1<=k<=len(candidates)or type(refine_exact)is not bool or type(max_exact_rows)is not int or not 0<=max_exact_rows<=256 or missing not in ('free','refuse')or type(ratio)is not tuple or len(ratio)!=2:raise ValueError('bounded rank policy')
    m,n=_ratio(*ratio);prec=np.asarray(depths)
    if prec.shape!=(len(spec.labels),)or prec.dtype.kind not in 'iu' or (prec<0).any()or(prec>16).any():raise ValueError('bounded explicit phase precision')
    prec=prec.astype(np.int64,copy=True)
    scope=_CurrentFacetScope(body,namespace,spec,(query,),candidates,max_reads,_pool)
    if any(scope.packets[query]==scope.packets[r]for r in candidates):raise ValueError('query excluded from explicit candidate inventory')
    return scope,prec,m,n

def observed_phase_ranking(body,*,namespace,spec,query,candidates,basis,depths,ratio=(1,1),k=5,
                           missing='free',refine_exact=True,max_exact_rows=256,max_reads=4096,_pool=None):
    scope,prec,m,n=_rank_preflight(body,namespace,spec,query,candidates,basis,depths,ratio,k,missing,refine_exact,max_exact_rows,max_reads,_pool)
    recipe=sha256(encode(dict(version='goa.current-phase-ranking.v1',namespace=namespace,chart=spec.key,scope=spec.scope,context=spec.context,time=spec.time,labels=spec.labels,
        basis=basis.digest,query=scope.ref_wire(query),candidates=tuple(scope.ref_wire(r)for r in candidates),depths=tuple(map(int,prec)),ratio=(m,n),k=k,missing=missing,refine=refine_exact,max_exact=max_exact_rows))).hexdigest()
    rows=[];bits=bytes_=score_calls=0;query_proof=None
    def finish(status,model=None,decision=None,possible=(),prefix=(),top=()):
        return CurrentPhaseRank(namespace,recipe,model,decision,status,query_proof,tuple(rows),tuple(possible),tuple(prefix),tuple(top),scope.source_calls,scope.source_inspected,scope.source_bytes,bytes_,bits,score_calls)
    if scope.status!='ready':return finish(scope.status)
    q,why,query_proof=scope.current(query)
    if why is not None or not np.isfinite(q).all():return finish('unqualified_exact_query')
    query_turns=np.remainder((basis.matrix@(q@_SIMPLEX).ravel()+basis.bias)*(m/n),1.)
    qp=exact_phase(query_turns)
    full={}
    for i,r in enumerate(candidates):
        v,why,p=scope.current(r)
        if why is not None:
            rows.append(RankedPhaseCandidate(r.anchor,r.identity,p,why,None,(),0,None,None,None));continue
        known=np.isfinite(v).all(-1)
        if missing=='refuse' and ((prec>0)&~known).any():
            rows.append(RankedPhaseCandidate(r.anchor,r.identity,p,'missing_requested_facet',None,(),0,None,None,None));continue
        kk=np.where(known,prec,0)
        e=triangular_envelope(v,kk,engine='vectorized');wire=encode_triangle_wire(e)
        bounds=resonance_bounds(qp,fractional_lifted_arc(phase_image(e,basis),m,n))
        if known.all():full[i]=v
        rows.append(RankedPhaseCandidate(r.anchor,r.identity,p,'current_cell',wire,e.depths,e.logical_bits,bounds.lower,bounds.upper,None))
        bits+=e.logical_bits;bytes_+=len(wire)
    # An unqualified explicit candidate cannot be silently removed from
    # inventory. No rank decision over a source-incomplete set.
    if any(r.lower is None for r in rows):return finish('unqualified_candidate_scope')
    lower=np.array([r.lower for r in rows]);upper=np.array([r.upper for r in rows])
    kth=np.partition(lower,len(lower)-k)[len(lower)-k]
    survivors=np.flatnonzero(upper>=kth)
    chosen=[i for i in survivors if i in full]
    # Exact scoring is only actual fully observed current coordinates;
    # if budget too low, leave all remaining intervals unrefined.
    if refine_exact and len(chosen)<=max_exact_rows:
        for i in chosen:
            phase=np.remainder((basis.matrix@(full[i]@_SIMPLEX).ravel()+basis.bias)*(m/n),1.)
            score=float(np.mean(np.cos(TAU*(query_turns-phase))))
            # Compare stock exact float to conservative cell bound.
            if not rows[i].lower<=score<=rows[i].upper:raise ValueError('exact observed score outside declared cell')
            rows[i]=replace(rows[i],lower=score,upper=score,exact_score=score,reason='exact_current_score');score_calls+=1
    lower=np.array([r.lower for r in rows]);upper=np.array([r.upper for r in rows]);kth=np.partition(lower,len(lower)-k)[len(lower)-k]
    possible=tuple(map(int,np.flatnonzero(upper>=kth)))
    prefix=[];top=();status='unresolved_rank'
    if all(rows[i].exact_score is not None for i in possible):
        order=sorted(possible,key=lambda i:(-rows[i].exact_score,i));top=tuple(order[:k]);prefix=list(top);status='exact_current_topk'
    else:
        remaining=list(possible)
        while len(prefix)<k and remaining:
            i=max(remaining,key=lambda j:(rows[j].lower,-j));others=[j for j in remaining if j!=i]
            if others and rows[i].lower<=max(rows[j].upper for j in others):break
            prefix.append(i);remaining.remove(i)
        if len(prefix)==k:status='certified_interval_order'
        elif prefix:status='certified_prefix_only'
    model=sha256(encode(dict(version='goa.phase-ranking-model.v1',recipe=recipe,query_frame=query_proof.frame_sha,query_pins=query_proof.pins,
        candidates=tuple((r.anchor,r.identity,r.source.frame_sha,r.source.pins,r.source.role,r.cell_packet.hex())for r in rows)))).hexdigest()
    decision=sha256(encode(dict(version='goa.phase-ranking-decision.v1',model=model,status=status,possible=possible,prefix=tuple(prefix),top=top,
        values=tuple((r.lower,r.upper,r.exact_score)for r in rows)))).hexdigest()
    return finish(status,model,decision,possible,prefix,top)

def verify_observed_phase_rank(body,*,receipt,**request):
    if type(receipt)is not CurrentPhaseRank:return None
    now=observed_phase_ranking(body,**request)
    return now if now.model_sha is not None and now==receipt else None
