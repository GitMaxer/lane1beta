"""Current explicit mixed geometry with source-qualified compact cells."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from .observed_mixed_atlas import _prepare_mixed_scope,_current_mixed_models
from .quantized_facet_wire import encode_precision,decode_precision
from .triangular_facet_geometry import triangular_envelope
from .triangular_facet_wire import encode_triangle_wire,decode_triangle_wire
from .interval_facet_geometry import envelope_membership
from .joint_triangular_geometry import joint_triangle_membership

@dataclass(frozen=True)
class CompactMixedCandidate:
    anchor:str
    identity:str
    state:int|None
    reason:str
    decisions:tuple
    source:object
    cell_packet:bytes|None
    binding_sha:str|None
    actual_precision:tuple
    logical_bits:int
    decision_sha:str|None=None
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ObservedCompactMixedResult:
    namespace:str
    recipe_sha:str
    original_recipe_sha:str
    status:str
    scope_complete:bool
    anchors:tuple
    radii2:tuple
    rows:tuple
    source_calls:int
    source_inspected:int
    source_bytes:int
    coordinate_wire_bytes:int
    logical_bits:int
    solver_calls:int
    model_sha:str|None=None
    execution_permitted:bool=field(default=False,init=False)

def _compact_policy(spec,precision,codec,missing,mode,engine,max_solver_calls):
    if codec not in ('triangle','box') or missing not in ('free','refuse')or mode not in ('independent','separate','joint')or engine not in ('scalar','vectorized') or (codec=='box' and mode!='independent')or type(max_solver_calls)is not int or not 0<=max_solver_calls<=256:
        raise ValueError('bounded compact geometry policy')
    k=np.asarray(precision)
    if k.shape!=(len(spec.labels),)or k.dtype.kind not in 'iu' or (k<0).any()or(k>(16 if codec=='triangle'else 8)).any():raise ValueError('bounded explicit precision')
    k=k.astype(np.int64,copy=True)
    return k

def observed_compact_mixed_intersection(body,*,namespace,spec,positive,exclusions=(),candidates,
                                        precision,codec='triangle',missing='free',mode='independent',engine='scalar',
                                        weights=None,max_reads=4096,max_solver_calls=256,_pool=None):
    k=_compact_policy(spec,precision,codec,missing,mode,engine,max_solver_calls)
    scope,w,refs,groups,original=_prepare_mixed_scope(body,namespace,spec,positive,exclusions,candidates,weights,max_reads,_pool)
    recipe=sha256(encode(dict(version='goa.observed-compact-mixed.v1',original=original,codec=codec,missing=missing,precision=tuple(map(int,k))))).hexdigest()
    status,anchors,radii,models=_current_mixed_models(scope,refs,groups,w,spec)
    rows=[];solvers=bytes_=bits_=0
    # Candidate-cell binding alone is not a decision certificate. Bind
    # model to actual current anchor proofs and measured radii, even if
    # an equal-value source revision leaves all numeric coordinates equal.
    model_sha=None if status!='ready' else sha256(encode(dict(version='goa.compact-mixed-model.v1',recipe=recipe,
        anchors=tuple((a.frame_sha,a.pins,a.role)for a in anchors),radii=radii,
        geometry=tuple((reg.a.tolist(),reg.lo.tolist(),reg.hi.tolist(),c.tolist(),rs.tolist())for reg,c,rs in models)))).hexdigest()
    def finish(status,complete=False):
        return ObservedCompactMixedResult(namespace,recipe,original,status,complete,anchors,radii,tuple(rows),scope.source_calls,scope.source_inspected,scope.source_bytes,bytes_,bits_,solvers,model_sha)
    if status!='ready':return finish(status)
    for r in candidates:
        v,why,p=scope.current(r)
        if why is not None:
            rows.append(CompactMixedCandidate(r.anchor,r.identity,None,why,(),p,None,None,(),0));continue
        known=np.isfinite(v).all(-1)
        if missing=='refuse' and ((k>0)&~known).any():
            rows.append(CompactMixedCandidate(r.anchor,r.identity,None,'missing_requested_facet',(),p,None,None,(),0));continue
        kk=np.where(known,k,0)
        if codec=='triangle':
            cell=triangular_envelope(v,kk,engine=engine);wire=encode_triangle_wire(cell);cell=decode_triangle_wire(wire,engine=engine)
        else:
            wire=encode_precision(v,kk);cell,_=decode_precision(wire)
        bind=sha256(encode(dict(version='goa.compact-mixed-candidate.v1',recipe=recipe,query=scope.ref_wire(r)[2],anchor=r.anchor,identity=r.identity,frame=p.frame_sha,wire=wire.hex()))).hexdigest()
        decisions=[];before_solvers=solvers
        for reg,c,rs in models:
            if codec=='triangle':
                d=joint_triangle_membership(reg,c,rs,cell,weights=w,mode=mode,max_solver_calls=min(3,max_solver_calls-solvers));solvers+=d.solver_calls
            else:d=envelope_membership(reg,c,rs,cell,weights=w)
            decisions.append(d)
        state=min((decisions[0].state,*(-d.state for d in decisions[1:])))
        cert=[]
        for d in decisions:
            if codec=='triangle':
                cert.append(dict(state=d.state,method=d.method,lower=d.certified_lower,weights=d.certificate_weights,solvers=d.solver_calls))
            else:
                cert.append(dict(state=d.state,linear_lower=tuple(map(float,d.linear_lower)),linear_upper=tuple(map(float,d.linear_upper)),ball_lower=tuple(map(float,d.ball_lower)),ball_upper=tuple(map(float,d.ball_upper))))
        decision_sha=sha256(encode(dict(version='goa.compact-mixed-decision.v1',cell=bind,model=model_sha,mode=mode,solver_budget=max_solver_calls-before_solvers,decisions=cert,state=state))).hexdigest()
        bits_=bits_+cell.logical_bits;bytes_+=len(wire)
        rows.append(CompactMixedCandidate(r.anchor,r.identity,state,('inside_geometry'if state==1 else 'outside_geometry'if state==-1 else 'ambiguous_geometry'),tuple(decisions),p,wire,bind,tuple(map(int,kk)),cell.logical_bits,decision_sha))
    complete=all(r.state is not None for r in rows)
    return finish('current_explicit_scope'if complete else 'partial_scope',complete)
