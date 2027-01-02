"""Actual HKB current source-local residual chart proof.

No direct A-C FIT anchors, no graph, no HKB write. Local candidate
only inside measured common convex-support inner ball. Global
numerical fallback separately reported on local refusal, not an
observed target or local source authority.
"""
from dataclasses import dataclass,field,replace
from hashlib import sha256
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,encode
from .cross_space import Region,extract
from .exact_scope import exact_region_equal,exact_region_sha
from .support_composition import pair_rows
from .support_composition_hkb import CompQuery,_current_spec,_observations
from .disjoint_bridge_hkb import _declared,_actual
from .local_bridge import LocalBridge,fit_local_bridge

@dataclass(frozen=True)
class LocalProof:
    namespace:str
    route:tuple
    support:tuple[Region,...]
    fit:tuple
    cal:tuple
    model:LocalBridge
    rank:int
    clusters:int
    neighborhood:str
    route_mode:str
    residual_kind:str
    shrink:float
    budget:int
    tolerance:float
    minimum_coverage:float
    minimum_gain:float
    anchor_sets:tuple
    declared_groups:tuple
    actual_groups:tuple
    proof_sha:str
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class LocalAcquisition:
    status:str
    proof:LocalProof|None=None
    hkb_calls:int=0
    hkb_inspected:int=0
    receipt_bytes:int=0
    fit_ms:float=0.
    cal_coverage:float=0.
    cal_gain:float=0.
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class LocalProjection:
    status:str
    prediction:tuple=()
    global_fallback:tuple=()
    local_weights:tuple=()
    pins:tuple=()
    roles:tuple=()
    decision_sha:str|None=None
    hkb_calls:int=0
    hkb_inspected:int=0
    receipt_bytes:int=0
    refit_ms:float=0.
    execution_permitted:bool=field(default=False,init=False)

def _model(regions,route,fit,cal,rank,clusters,neighborhood,route_mode,residual_kind,shrink,budget):
    charts,C,_,_=_observations(regions,route,fit,cal);i,j,k=route;A,B1=pair_rows(charts,i,j);B2,T=pair_rows(charts,j,k)
    return fit_local_bridge(A,B1,B2,T,rank=rank,clusters=clusters,neighborhood=neighborhood,route=route_mode,residual_kind=residual_kind,shrink=shrink,budget=budget),C

def _cal(m,C,route,tolerance,minimum_coverage,minimum_gain):
    pred,active,_,global_y=m.predict(C[route[0]]);truth=C[route[-1]];coverage=float(np.mean(active));err=float(np.mean((pred-truth)**2));old=float(np.mean((global_y-truth)**2));gain=1-err/max(old,1e-12)
    fits=bool(active.any())and float(np.max(np.linalg.norm((pred-truth)[active],axis=1)))<=tolerance
    return fits and coverage>=minimum_coverage and gain>=minimum_gain,coverage,gain

def _digest(p):
    return sha256(encode(dict(version='goa.current-local-bridge.v1',namespace=p.namespace,route=p.route,model=p.model.digest,rank=p.rank,clusters=p.clusters,neighborhood=p.neighborhood,route_mode=p.route_mode,residual_kind=p.residual_kind,shrink=p.shrink,budget=p.budget,tolerance=p.tolerance,minimum_coverage=p.minimum_coverage,minimum_gain=p.minimum_gain,anchors=p.anchor_sets,declared=p.declared_groups,actual=p.actual_groups,support=tuple(exact_region_sha(r)for r in p.support)))).hexdigest()

def acquire_local_bridge_hkb(body,specs,route,fit,cal,*,rank=1,clusters=2,neighborhood='voronoi',route_mode='hard',residual_kind='rank1',shrink=1.,budget=576,tolerance=.03,minimum_coverage=.2,minimum_gain=.0):
    if (type(body)is not KnowledgeBody or any(type(v)not in (int,float)or not np.isfinite(v)for v in (tolerance,minimum_coverage,minimum_gain))or tolerance<=0 or not 0<minimum_coverage<=1 or not 0<=minimum_gain<1):return LocalAcquisition('invalid_local_policy')
    try:anchors,declared=_declared(route,fit);scope=_current_spec(specs,route,fit,cal)
    except (ValueError,TypeError,AttributeError):return LocalAcquisition('invalid_disjoint_fit_inventory')
    journal=len(body._journal);atlas=extract(body,scope);regions=tuple(atlas.region(s.key)for s in scope);t=perf_counter();cost=dict(hkb_calls=atlas.hkb_calls,hkb_inspected=atlas.hkb_inspected,receipt_bytes=atlas.receipt_bytes)
    try:actual=_actual(SimpleNamespace(support=regions),anchors)
    except (ValueError,TypeError,AttributeError):return LocalAcquisition('actual_fit_group_dependency_refused',**cost)
    try:m,C=_model(regions,route,fit,cal,rank,clusters,neighborhood,route_mode,residual_kind,shrink,budget)
    except (ValueError,ArithmeticError,TypeError,np.linalg.LinAlgError):return LocalAcquisition('local_geometry_or_budget_refused',**cost,fit_ms=(perf_counter()-t)*1000)
    ms=(perf_counter()-t)*1000
    if len(body._journal)!=journal:return LocalAcquisition('group_or_owner_changed',**cost,fit_ms=ms)
    ok,cv,gain=_cal(m,C,route,tolerance,minimum_coverage,minimum_gain)
    if not ok:return LocalAcquisition('independent_local_cal_refused',**cost,fit_ms=ms,cal_coverage=cv,cal_gain=gain)
    p=LocalProof(atlas.namespace,route,regions,fit,cal,m,rank,clusters,neighborhood,route_mode,residual_kind,float(shrink),budget,tolerance,minimum_coverage,minimum_gain,anchors,declared,actual,'')
    return LocalAcquisition('local_prediction_model_only',replace(p,proof_sha=_digest(p)),**cost,fit_ms=ms,cal_coverage=cv,cal_gain=gain)

def project_local_bridge_current(body,proof,query):
    if type(body)is not KnowledgeBody or type(proof)is not LocalProof or body._owner.namespace!=proof.namespace or type(proof.model)is not LocalBridge or type(query)is not CompQuery:return LocalProjection('foreign_or_invalid_proof')
    if (any(type(v)not in (int,float)or not np.isfinite(v)for v in (proof.tolerance,proof.minimum_coverage,proof.minimum_gain))or proof.tolerance<=0 or not 0<proof.minimum_coverage<=1 or not 0<=proof.minimum_gain<1
        or type(proof.budget)is not int or proof.budget<1 or type(proof.support)is not tuple or any(type(r)is not Region for r in proof.support)):return LocalProjection('invalid_local_policy')
    try:
        anchors,declared=_declared(proof.route,proof.fit);actual=_actual(proof,anchors)
        if (anchors,declared,actual,_digest(proof))!=(proof.anchor_sets,proof.declared_groups,proof.actual_groups,proof.proof_sha):return LocalProjection('invalid_local_support_proof')
        scopes=_current_spec(tuple(r.spec for r in proof.support),proof.route,proof.fit,proof.cal)
        if scopes!=tuple(r.spec for r in proof.support):return LocalProjection('invalid_exact_support_scope')
        if type(query.anchor)is not str or query.anchor in {v.anchor for v in (*proof.fit,*proof.cal)}:return LocalProjection('query_not_disjoint')
        q=Query.parse(query.packet);s=scopes[0]
        if (q.scope,q.context,q.time)!=(s.scope,s.context,s.time)or len(q.orientations)!=1 or q.uncertain:return LocalProjection('invalid_query_scope')
        o=q.orientations[0];base=Query.parse(s.packets[0]).orientations[0]
        if o.confidence<=0 or (o.predicate,o.from_role,o.to_role)!=(base.predicate,base.from_role,base.to_role):return LocalProjection('invalid_query_role')
    except (ValueError,TypeError,AttributeError):return LocalProjection('invalid_support_inventory')
    journal=len(body._journal);atlas=extract(body,scopes);regions=tuple(atlas.region(s.key)for s in scopes);cost=dict(hkb_calls=atlas.hkb_calls,hkb_inspected=atlas.hkb_inspected,receipt_bytes=atlas.receipt_bytes)
    if any(not exact_region_equal(x,y)for x,y in zip(proof.support,regions,strict=True)):return LocalProjection('stale_support',**cost)
    t=perf_counter()
    try:m,C=_model(regions,proof.route,proof.fit,proof.cal,proof.rank,proof.clusters,proof.neighborhood,proof.route_mode,proof.residual_kind,proof.shrink,proof.budget)
    except (ValueError,TypeError,ArithmeticError,np.linalg.LinAlgError):return LocalProjection('local_refit_refused',**cost)
    ms=(perf_counter()-t)*1000
    if m.digest!=proof.model.digest or not _cal(m,C,proof.route,proof.tolerance,proof.minimum_coverage,proof.minimum_gain)[0]:return LocalProjection('forged_or_changed_local_model',**cost,refit_ms=ms)
    qa=extract(body,(replace(scopes[0],packets=(query.packet,)),));qr=qa.region(scopes[0].key)
    cost.update(hkb_calls=atlas.hkb_calls+qa.hkb_calls,hkb_inspected=atlas.hkb_inspected+qa.hkb_inspected,receipt_bytes=atlas.receipt_bytes+qa.receipt_bytes)
    try:p=qr.point(query.anchor)
    except KeyError:return LocalProjection('query_not_observed',**cost,refit_ms=ms)
    if q.wire()not in {e.packet for e in p.evidence}:return LocalProjection('query_packet_binding_mismatch',**cost,refit_ms=ms)
    points=tuple(v for r in regions for v in r.points)
    if {pin[2]for pin in p.pins}&{pin[2]for v in points for pin in v.pins}:return LocalProjection('query_actual_group_overlaps_support',**cost,refit_ms=ms)
    pred,active,w,global_y=m.predict(np.asarray(p.coordinate)[None,:]);pins=tuple(sorted({q for v in(p,*points)for q in v.pins}));roles=tuple(sorted({q for v in(p,*points)for q in v.roles}))
    if len(body._journal)!=journal:return LocalProjection('group_or_owner_changed',**cost,refit_ms=ms)
    status='local_numeric_prediction_only'if active[0]else'local_support_refused';value=tuple(map(float,pred[0]))if active[0]else();fallback=tuple(map(float,global_y[0]));ww=tuple(map(float,w[0]))
    decision=sha256(encode(dict(version='goa.current-local-bridge-prediction.v1',proof=proof.proof_sha,query=exact_region_sha(qr),status=status,prediction=value,global_fallback=fallback,local_weights=ww,pins=pins,roles=roles))).hexdigest()
    return LocalProjection(status,value,fallback,ww,pins,roles,decision,**cost,refit_ms=ms)
