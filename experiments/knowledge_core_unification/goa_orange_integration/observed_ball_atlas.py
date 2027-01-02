"""Explicit current observed prototype balls in a local simplex chart."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from .observed_facet_bounds import FacetRequest
from .current_facet_scope import _CurrentFacetScope
from .partial_ball_geometry import partial_ball_membership

@dataclass(frozen=True)
class AnchorBall:
    center:FacetRequest
    radius2:float|None=None
    radius_from:FacetRequest|None=None
    slack:float=0.

@dataclass(frozen=True)
class BallCandidate:
    anchor:str
    identity:str
    state:int|None
    reason:str
    decisions:tuple
    source:object
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class ObservedBallResult:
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

def observed_ball_intersection(body,*,namespace,spec,positive,exclusions=(),candidates,weights=None,
                              mode='independent',max_reads=4096,max_pair_checks=4096,max_dual_calls=256):
    if type(positive)is not tuple or not 1<=len(positive)<=16 or type(exclusions)is not tuple or len(exclusions)>8 or any(type(g)is not tuple or not 1<=len(g)<=16 for g in exclusions):
        raise ValueError('bounded explicit ball groups')
    groups=(positive,*exclusions)
    if sum(map(len,groups))>32 or any(type(c)is not AnchorBall for g in groups for c in g):raise ValueError('bounded explicit ball inventory')
    if mode not in ('independent','pair','dual')or type(max_pair_checks)is not int or not 0<=max_pair_checks<=65536 or type(max_dual_calls)is not int or not 0<=max_dual_calls<=256:
        raise ValueError('bounded numerical ball proposal cap')
    refs=[]
    for group in groups:
        for ball in group:
            if (ball.radius2 is None)==(ball.radius_from is None):raise ValueError('explicit squared radius or observed radius anchor required')
            if not isinstance(ball.slack,(int,float))or isinstance(ball.slack,bool)or not np.isfinite(ball.slack)or not 0<=ball.slack<=1e3:raise ValueError('bounded geometric radius slack')
            if ball.radius2 is not None and (not isinstance(ball.radius2,(int,float))or isinstance(ball.radius2,bool)or not np.isfinite(ball.radius2)or ball.radius2<0 or ball.radius2+ball.slack>1e9):raise ValueError('bounded squared radius')
            refs.append(ball.center)
            if ball.radius_from is not None:refs.append(ball.radius_from)
    refs=tuple(refs)
    scope=_CurrentFacetScope(body,namespace,spec,refs,candidates,max_reads)
    w=np.ones(len(spec.labels))if weights is None else np.array(weights,dtype=np.float64,copy=True)
    if w.shape!=(len(spec.labels),)or not np.isfinite(w).all()or(w<=0).any()or(w>1e6).any():raise ValueError('positive common geometric metric')
    recipe=sha256(encode(dict(version='goa.observed-ball.v1',namespace=namespace,chart=spec.key,scope=spec.scope,context=spec.context,time=spec.time,labels=spec.labels,weights=tuple(map(float,w)),
        groups=[[(scope.ref_wire(c.center),None if c.radius2 is None else float(c.radius2),None if c.radius_from is None else scope.ref_wire(c.radius_from),float(c.slack))for c in g]for g in groups],candidates=[scope.ref_wire(r)for r in candidates]))).hexdigest()
    anchors={};positions={};radii=[];rows=[];pair_used=dual_used=0
    def finish(status,complete=False):
        return ObservedBallResult(namespace,recipe,status,complete,tuple(anchors.values()),tuple(radii),tuple(rows),scope.source_calls,scope.source_inspected,scope.source_bytes,pair_used,dual_used)
    if scope.status!='ready':return finish(scope.status)
    for r in refs:
        packet=scope.packets[r]
        if packet not in anchors:
            x,reason,proof=scope.current(r);anchors[packet]=proof
            if reason is not None or not np.isfinite(x).all():return finish('unqualified_ball_anchor')
            positions[packet]=x
    models=[]
    for group in groups:
        centers=[];rs=[]
        for c in group:
            x=positions[scope.packets[c.center]]
            R=float(c.radius2)if c.radius2 is not None else float(np.sum(np.sum((x-positions[scope.packets[c.radius_from]])**2,axis=-1)*w))
            R+=float(c.slack)
            centers.append(x);rs.append(R)
        models.append((np.stack(centers),np.asarray(rs)));radii.append(tuple(rs))
    for r in candidates:
        v,why,p=scope.current(r)
        if why is not None:rows.append(BallCandidate(r.anchor,r.identity,None,why,(),p));continue
        decisions=[]
        for c,rs in models:
            method=mode
            if mode=='pair' and pair_used>=max_pair_checks:method='independent'
            if mode=='dual' and dual_used>=max_dual_calls:method='independent'
            d=partial_ball_membership(c,rs,v,weights=w,mode=method,max_pairs=min(64,max_pair_checks-pair_used))
            pair_used+=d.pair_checks;dual_used+=d.dual_calls;decisions.append(d)
        state=min((decisions[0].state,*(-d.state for d in decisions[1:])))
        rows.append(BallCandidate(r.anchor,r.identity,state,('inside_geometry'if state==1 else 'outside_geometry'if state==-1 else 'ambiguous_geometry'),tuple(decisions),p))
    complete=all(r.state is not None for r in rows)
    return finish('current_explicit_scope'if complete else 'partial_scope',complete)
