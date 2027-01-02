"""Call-local source-current mixed ball and orientation geometry."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from ..goa_orange.cross_space import _SIMPLEX
from .current_facet_scope import _CurrentFacetScope
from .observed_constraint_atlas import AnchorComparison
from .observed_ball_atlas import AnchorBall
from .region import Region,SourcePin
from .mixed_geometry import mixed_membership

@dataclass(frozen=True)
class MixedGroup:
    comparisons:tuple
    balls:tuple

@dataclass(frozen=True)
class MixedCandidate:
    anchor:str
    identity:str
    state:int|None
    reason:str
    decisions:tuple
    source:object
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ObservedMixedResult:
    namespace:str
    recipe_sha:str
    status:str
    scope_complete:bool
    anchors:tuple
    radii2:tuple
    rows:tuple
    source_calls:int
    source_inspected:int
    source_bytes:int
    pair_checks:int
    dual_calls:int
    execution_permitted:bool=field(default=False,init=False)

def _prepare_mixed_scope(body,namespace,spec,positive,exclusions,candidates,weights,max_reads,_pool=None):
    if type(exclusions)is not tuple or len(exclusions)>8:raise ValueError('bounded explicit mixed groups')
    groups=(positive,*exclusions)
    if any(type(g)is not MixedGroup or type(g.comparisons)is not tuple or type(g.balls)is not tuple or not 1<=len(g.comparisons)<=15 or not 1<=len(g.balls)<=16 for g in groups):raise ValueError('typed nonempty mixed groups')
    if sum(2*len(g.comparisons)+len(g.balls)for g in groups)>32:raise ValueError('aggregate violation row cap')
    def number(x,hi):return isinstance(x,(int,float)) and not isinstance(x,bool) and np.isfinite(x) and 0<=x<=hi
    refs=[]
    for group in groups:
        for comp in group.comparisons:
            if type(comp)is not AnchorComparison or not number(comp.slack,1e3):raise ValueError('explicit bounded comparison')
            refs.extend((comp.near,comp.far))
        for ball in group.balls:
            if type(ball)is not AnchorBall or (ball.radius2 is None)==(ball.radius_from is None) or not number(ball.slack,1e3) or (ball.radius2 is not None and not number(ball.radius2,1e9-ball.slack)):raise ValueError('explicit bounded prototype ball')
            refs.append(ball.center)
            if ball.radius_from is not None:refs.append(ball.radius_from)
    refs=tuple(refs)
    scope=_CurrentFacetScope(body,namespace,spec,refs,candidates,max_reads,_pool)
    w=np.ones(len(spec.labels))if weights is None else np.array(weights,dtype=np.float64,copy=True)
    if w.shape!=(len(spec.labels),)or not np.isfinite(w).all()or(w<=0).any()or(w>1e6).any():raise ValueError('bounded positive common ball metric')
    rawgroups=[dict(comparisons=[(scope.ref_wire(c.near),scope.ref_wire(c.far),float(c.slack))for c in g.comparisons],
                    balls=[(scope.ref_wire(ball.center),None if ball.radius2 is None else float(ball.radius2),None if ball.radius_from is None else scope.ref_wire(ball.radius_from),float(ball.slack))for ball in g.balls])for g in groups]
    recipe=sha256(encode(dict(version='goa.observed-mixed.v1',namespace=namespace,chart=spec.key,scope=spec.scope,context=spec.context,time=spec.time,labels=spec.labels,weights=tuple(map(float,w)),groups=rawgroups,candidates=[scope.ref_wire(r)for r in candidates]))).hexdigest()
    return scope,w,refs,groups,recipe

def _current_mixed_models(scope,refs,groups,w,spec):
    anchors={};positions={};radii=[]
    if scope.status!='ready':return scope.status,(),(),()
    for r in refs:
        packet=scope.packets[r]
        if packet not in anchors:
            x,reason,proof=scope.current(r);anchors[packet]=proof
            if reason is not None or not np.isfinite(x).all():return 'unqualified_mixed_anchor',tuple(anchors.values()),(),()
            positions[packet]=x
    models=[]
    for group in groups:
        A=[];lo=[];hi=[];pins=[];centers=[];rs=[]
        for comp in group.comparisons:
            a=(positions[scope.packets[comp.near]]@_SIMPLEX).ravel();b=(positions[scope.packets[comp.far]]@_SIMPLEX).ravel()
            normal=2*(b-a);high=float(b@b-a@a+float(comp.slack))
            low=min(float(np.min(normal.reshape(-1,2)@_SIMPLEX.T,axis=-1).sum())-1.,high-1.)
            A.append(normal);lo.append(low);hi.append(high)
            for r in (comp.near,comp.far):
                packet=scope.packets[r];pins.append(SourcePin(sha256(packet).hexdigest(),anchors[packet].frame_sha))
        for ball in group.balls:
            x=positions[scope.packets[ball.center]]
            R=float(ball.radius2)if ball.radius2 is not None else float(np.sum(np.sum((x-positions[scope.packets[ball.radius_from]])**2,axis=-1)*w))
            R+=float(ball.slack);centers.append(x);rs.append(R)
        models.append((Region(spec.key,np.asarray(A),np.asarray(lo),np.asarray(hi),tuple(pins)),np.stack(centers),np.asarray(rs)));radii.append(tuple(rs))
    return 'ready',tuple(anchors.values()),tuple(radii),tuple(models)

def observed_mixed_intersection(body,*,namespace,spec,positive,exclusions=(),candidates,weights=None,
                               mode='separate',max_reads=4096,max_pair_checks=4096,max_dual_calls=256):
    if mode not in ('independent','separate','pair','dual')or type(max_pair_checks)is not int or not 0<=max_pair_checks<=65536 or type(max_dual_calls)is not int or not 0<=max_dual_calls<=256:raise ValueError('bounded numerical proposal budget')
    scope,w,refs,groups,recipe=_prepare_mixed_scope(body,namespace,spec,positive,exclusions,candidates,weights,max_reads)
    status,anchors,radii,models=_current_mixed_models(scope,refs,groups,w,spec)
    rows=[];pair_used=dual_used=0
    def finish(status,complete=False):
        return ObservedMixedResult(namespace,recipe,status,complete,anchors,radii,tuple(rows),scope.source_calls,scope.source_inspected,scope.source_bytes,pair_used,dual_used)
    if status!='ready':return finish(status)
    for r in candidates:
        v,why,p=scope.current(r)
        if why is not None:rows.append(MixedCandidate(r.anchor,r.identity,None,why,(),p));continue
        decisions=[]
        for reg,c,rs in models:
            d=mixed_membership(reg,c,rs,v,weights=w,mode=mode,max_pairs=min(24,max_pair_checks-pair_used),max_dual_calls=min(3,max_dual_calls-dual_used))
            pair_used+=d.pair_checks;dual_used+=d.dual_calls;decisions.append(d)
        state=min((decisions[0].state,*(-d.state for d in decisions[1:])))
        rows.append(MixedCandidate(r.anchor,r.identity,state,('inside_geometry'if state==1 else 'outside_geometry'if state==-1 else 'ambiguous_geometry'),tuple(decisions),p))
    complete=all(r.state is not None for r in rows)
    return finish('current_explicit_scope'if complete else 'partial_scope',complete)
