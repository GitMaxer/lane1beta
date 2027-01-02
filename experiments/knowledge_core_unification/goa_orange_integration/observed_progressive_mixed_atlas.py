"""Call-local actual typed source + progressive intrinsic cell decisions."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from .observed_mixed_atlas import _prepare_mixed_scope,_current_mixed_models
from .triangular_facet_geometry import triangular_envelope,TriangleEnvelope,triangle_membership
from .progressive_triangle_read import choose_triangle_refinement,_static
from .progressive_triangle_wire import encode_triangle_prefix_stream
from .sparse_triangle_stream import encode_sparse_triangle_stream

@dataclass(frozen=True)
class MixedPrefixStage:
    budget:int
    logical_bits:int
    state:int
    callbacks:int
    depths:tuple
    decisions:tuple
    effective_budget:int=0
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ProgressiveMixedCandidate:
    anchor:str
    identity:str
    state:int|None
    reason:str
    source:object
    stages:tuple
    path_stream:bytes|None
    decision_sha:str|None
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ObservedProgressiveMixedResult:
    namespace:str
    recipe_sha:str
    original_recipe_sha:str
    model_sha:str|None
    status:str
    scope_complete:bool
    anchors:tuple
    radii2:tuple
    rows:tuple
    source_calls:int
    source_inspected:int
    source_bytes:int
    path_wire_bytes:int
    logical_bits:int
    callbacks:int
    execution_permitted:bool=field(default=False,init=False)

def observed_progressive_mixed_intersection(body,*,namespace,spec,positive,exclusions=(),candidates,budgets,
                                            policy='uniform',missing='free',round_facets=None,max_callbacks=16,
                                            weights=None,max_reads=4096,engine='vectorized',budget_basis='requested',stream_codec='dense'):
    d=len(spec.labels)
    if type(budgets)is not tuple or not 1<=len(budgets)<=16 or any(type(b)is not int or not 2*d<=b<=32*d or b%2 for b in budgets)or tuple(sorted(set(budgets)))!=budgets:
        raise ValueError('ordered bounded mixed prefix budgets')
    if round_facets is None:round_facets=(d+2)//3
    if budget_basis not in ('requested','observed')or stream_codec not in ('dense','sparse')or policy not in ('uniform','static','active')or missing not in ('free','refuse')or engine not in ('scalar','vectorized')or type(round_facets)is not int or not 1<=round_facets<=d or type(max_callbacks)is not int or not 1<=max_callbacks<=16:
        raise ValueError('bounded mixed prefix policy')
    scope,w,refs,groups,original=_prepare_mixed_scope(body,namespace,spec,positive,exclusions,candidates,weights,max_reads)
    recipe=sha256(encode(dict(version='goa.observed-progressive-mixed.v1',original=original,budgets=budgets,policy=policy,missing=missing,round=round_facets,callback_cap=max_callbacks,budget_basis=budget_basis,stream_codec=stream_codec))).hexdigest()
    status,anchors,radii,models=_current_mixed_models(scope,refs,groups,w,spec)
    model_sha=None if status!='ready' else sha256(encode(dict(version='goa.progressive-mixed-model.v1',recipe=original,
        anchors=tuple((a.frame_sha,a.pins,a.role)for a in anchors),radii=radii,
        geometry=tuple((reg.a.tolist(),reg.lo.tolist(),reg.hi.tolist(),c.tolist(),rs.tolist())for reg,c,rs in models)))).hexdigest()
    rows=[];bytes_=bits_=calls_=0
    def finish(status,complete=False):
        return ObservedProgressiveMixedResult(namespace,recipe,original,model_sha,status,complete,anchors,radii,tuple(rows),scope.source_calls,scope.source_inspected,scope.source_bytes,bytes_,bits_,calls_)
    if status!='ready':return finish(status)
    static=sum((_static(reg,c,w)[0]for reg,c,rs in models),np.zeros(d))
    for req in candidates:
        v,why,p=scope.current(req)
        if why is not None:
            rows.append(ProgressiveMixedCandidate(req.anchor,req.identity,None,why,p,(),None,None));continue
        available=np.isfinite(v).all(-1)
        if missing=='refuse' and not available.all():
            rows.append(ProgressiveMixedCandidate(req.anchor,req.identity,None,'missing_requested_facet',p,(),None,None));continue
        fine=triangular_envelope(v,np.where(available,16,0),engine=engine)
        k=available.astype(np.int64);cells=[];stages=[]
        def read():
            # Only prefix cell is given to selection/geometry.
            e=TriangleEnvelope(tuple(map(int,k)),tuple(code>>(2*(int(last)-int(cur)))for code,last,cur in zip(fine.codes,fine.depths,k)),engine=engine)
            cells.append(e)
            decisions=tuple(triangle_membership(reg,c,rs,e,weights=w)for reg,c,rs in models)
            state=min((decisions[0].state,*(-x.state for x in decisions[1:])))
            return e,decisions,state
        cell,di,state=read()
        for budget in budgets:
            effective=budget if budget_basis=='requested'else 2*((budget//2)*int(available.sum())//d)
            while state==0 and 2*k.sum()<effective and len(cells)<max_callbacks:
                count=min(round_facets,effective//2-int(k.sum()))
                if policy=='active':
                    # Only unresolved group's already-known geometry drives
                    # the selection. Priority of explicit group order is
                    # deterministic and cannot inspect future child paths.
                    i=next((i for i,x in enumerate(di)if x.state==0),0)
                    reg,c,rs=models[i]
                    ix=choose_triangle_refinement(reg,c,w,cell,k,di[i],policy='active',count=count,available=available)
                else:
                    score=-k.astype(float)+static/(1.+float(static.max()))*.01 if policy=='uniform'else static*2.**(-k)
                    order=np.argsort(-np.where(available&(k<16),score,-np.inf),kind='stable')
                    ix=tuple(int(i)for i in order[:count]if available[i]and k[i]<16)
                if not ix:break
                k[list(ix)]+=1;cell,di,state=read()
            stages.append(MixedPrefixStage(budget,2*int(k.sum()),state,len(cells),tuple(map(int,k)),di,effective))
        stream=(encode_triangle_prefix_stream if stream_codec=='dense'else encode_sparse_triangle_stream)(tuple(cells))
        certificate=tuple(dict(budget=s.budget,effective_budget=s.effective_budget,bits=s.logical_bits,state=s.state,callbacks=s.callbacks,depths=s.depths,
                groups=tuple(dict(state=x.state,linear_lower=tuple(map(float,x.linear_lower)),linear_upper=tuple(map(float,x.linear_upper)),ball_lower=tuple(map(float,x.ball_lower)),ball_upper=tuple(map(float,x.ball_upper)))for x in s.decisions))for s in stages)
        bind=sha256(encode(dict(version='goa.progressive-mixed-decision.v1',recipe=recipe,model=model_sha,query=scope.ref_wire(req)[2],anchor=req.anchor,identity=req.identity,frame=p.frame_sha,stream=stream.hex(),stages=certificate))).hexdigest()
        bytes_+=len(stream);bits_+=cells[-1].logical_bits;calls_+=len(cells)
        reason='inside_geometry'if state==1 else 'outside_geometry'if state==-1 else 'callback_cap_unknown'if len(cells)>=max_callbacks else 'ambiguous_geometry'
        rows.append(ProgressiveMixedCandidate(req.anchor,req.identity,state,reason,p,tuple(stages),stream,bind))
    complete=all(r.state is not None for r in rows)
    return finish('current_explicit_scope'if complete else 'partial_scope',complete)
