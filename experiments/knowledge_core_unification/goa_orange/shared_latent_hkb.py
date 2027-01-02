"""Actual HKB disjoint-source latent B bridge proof.

No direct A-C FIT anchor, graph search, native action or HKB write.
Only fixed no-label latent maps are qualified here; context-oriented
numeric research has no source-current adapter.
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
from .shared_latent_bridge import LatentBridge,fit_shared_latent

@dataclass(frozen=True)
class LatentProof:
    namespace:str
    route:tuple
    support:tuple[Region,...]
    fit:tuple
    cal:tuple
    model:LatentBridge
    kind:str
    rank:int
    mode:str
    budget:int|None
    min_overlap:float
    max_condition:float
    tolerance:float
    anchor_sets:tuple
    declared_groups:tuple
    actual_groups:tuple
    proof_sha:str
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class LatentAcquisition:
    status:str
    proof:LatentProof|None=None
    hkb_calls:int=0
    hkb_inspected:int=0
    receipt_bytes:int=0
    fit_ms:float=0.
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class LatentProjection:
    status:str
    prediction:tuple=()
    pins:tuple=()
    roles:tuple=()
    decision_sha:str|None=None
    hkb_calls:int=0
    hkb_inspected:int=0
    receipt_bytes:int=0
    refit_ms:float=0.
    latent_candidate:tuple=()
    latent_rank:int=0
    unknown_B_complement:int=0
    execution_permitted:bool=field(default=False,init=False)

def _model(regions,route,fit,cal,kind,rank,mode,budget,min_overlap,max_condition):
    charts,C,_,_=_observations(regions,route,fit,cal);i,j,k=route;A,B1=pair_rows(charts,i,j);B2,T=pair_rows(charts,j,k)
    return fit_shared_latent(A,B1,B2,T,kind,rank,mode=mode,budget=budget,min_overlap=min_overlap,max_condition=max_condition),C

def _cal_ok(m,C,route,tolerance):
    pred,_=m.predict(C[route[0]]);return float(np.max(np.linalg.norm(pred-C[route[-1]],axis=1)))<=tolerance

def _proof_sha(p):
    return sha256(encode(dict(version='goa.current-shared-latent-bridge.v1',namespace=p.namespace,route=p.route,model=p.model.payload_digest,kind=p.kind,rank=p.rank,mode=p.mode,budget=p.budget,min_overlap=p.min_overlap,max_condition=p.max_condition,tolerance=p.tolerance,anchor_sets=p.anchor_sets,declared_groups=p.declared_groups,actual_groups=p.actual_groups,support=tuple(exact_region_sha(r)for r in p.support)))).hexdigest()

def acquire_shared_latent_hkb(body,specs,route,fit,cal,*,kind='overlap_harmonic',rank=2,mode='raw',budget=None,min_overlap=.05,max_condition=100.,tolerance=.03):
    if type(body)is not KnowledgeBody or type(rank)is not int or rank<1 or mode not in ('raw','diag')or type(tolerance)not in (int,float)or not np.isfinite(tolerance)or tolerance<=0:return LatentAcquisition('invalid_latent_policy')
    try:anchors,declared=_declared(route,fit);scope=_current_spec(specs,route,fit,cal)
    except (ValueError,TypeError,AttributeError):return LatentAcquisition('invalid_disjoint_fit_inventory')
    journal=len(body._journal);atlas=extract(body,scope);regions=tuple(atlas.region(s.key)for s in scope);t=perf_counter();cost=dict(hkb_calls=atlas.hkb_calls,hkb_inspected=atlas.hkb_inspected,receipt_bytes=atlas.receipt_bytes)
    try:actual=_actual(SimpleNamespace(support=regions),anchors)
    except (ValueError,TypeError,AttributeError):return LatentAcquisition('actual_fit_group_dependency_refused',**cost)
    try:m,C=_model(regions,route,fit,cal,kind,rank,mode,budget,min_overlap,max_condition)
    except (ValueError,TypeError,ArithmeticError,np.linalg.LinAlgError):return LatentAcquisition('latent_overlap_or_fit_refused',**cost,fit_ms=(perf_counter()-t)*1000)
    ms=(perf_counter()-t)*1000
    if len(body._journal)!=journal:return LatentAcquisition('group_or_owner_changed',**cost,fit_ms=ms)
    if not _cal_ok(m,C,route,tolerance):return LatentAcquisition('independent_cal_refused',**cost,fit_ms=ms)
    draft=LatentProof(atlas.namespace,route,regions,fit,cal,m,kind,rank,mode,budget,min_overlap,max_condition,tolerance,anchors,declared,actual,'')
    return LatentAcquisition('shared_latent_prediction_model_only',replace(draft,proof_sha=_proof_sha(draft)),**cost,fit_ms=ms)

def project_shared_latent_current(body,proof,query):
    if type(body)is not KnowledgeBody or type(proof)is not LatentProof or body._owner.namespace!=proof.namespace or type(query)is not CompQuery or type(proof.model)is not LatentBridge:return LatentProjection('foreign_or_invalid_proof')
    if type(proof.support)is not tuple or any(type(r)is not Region for r in proof.support)or type(proof.tolerance)not in (int,float)or not np.isfinite(proof.tolerance)or proof.tolerance<=0 or proof.mode not in ('raw','diag'):return LatentProjection('invalid_support_policy')
    try:
        anchors,declared=_declared(proof.route,proof.fit);actual=_actual(proof,anchors)
        if (anchors,declared,actual,_proof_sha(proof))!=(proof.anchor_sets,proof.declared_groups,proof.actual_groups,proof.proof_sha):return LatentProjection('invalid_disjoint_latent_proof')
        scopes=_current_spec(tuple(r.spec for r in proof.support),proof.route,proof.fit,proof.cal)
        if scopes!=tuple(r.spec for r in proof.support):return LatentProjection('invalid_exact_support_scope')
        if type(query.anchor)is not str or query.anchor in {v.anchor for v in (*proof.fit,*proof.cal)}:return LatentProjection('query_not_disjoint')
        q=Query.parse(query.packet);s=scopes[0]
        if (q.scope,q.context,q.time)!=(s.scope,s.context,s.time)or len(q.orientations)!=1 or q.uncertain:return LatentProjection('invalid_query_scope')
        o=q.orientations[0];base=Query.parse(s.packets[0]).orientations[0]
        if o.confidence<=0 or (o.predicate,o.from_role,o.to_role)!=(base.predicate,base.from_role,base.to_role):return LatentProjection('invalid_query_role')
    except (ValueError,TypeError,AttributeError):return LatentProjection('invalid_support_inventory')
    journal=len(body._journal);atlas=extract(body,scopes);regions=tuple(atlas.region(s.key)for s in scopes);cost=dict(hkb_calls=atlas.hkb_calls,hkb_inspected=atlas.hkb_inspected,receipt_bytes=atlas.receipt_bytes)
    if any(not exact_region_equal(x,y)for x,y in zip(proof.support,regions,strict=True)):return LatentProjection('stale_support',**cost)
    t=perf_counter()
    try:m,C=_model(regions,proof.route,proof.fit,proof.cal,proof.kind,proof.rank,proof.mode,proof.budget,proof.min_overlap,proof.max_condition)
    except (ValueError,TypeError,ArithmeticError,np.linalg.LinAlgError):return LatentProjection('latent_refit_refused',**cost)
    ms=(perf_counter()-t)*1000
    if m.payload_digest!=proof.model.payload_digest or not _cal_ok(m,C,proof.route,proof.tolerance):return LatentProjection('forged_or_changed_latent_model',**cost,refit_ms=ms)
    qa=extract(body,(replace(scopes[0],packets=(query.packet,)),));qr=qa.region(scopes[0].key)
    cost.update(hkb_calls=atlas.hkb_calls+qa.hkb_calls,hkb_inspected=atlas.hkb_inspected+qa.hkb_inspected,receipt_bytes=atlas.receipt_bytes+qa.receipt_bytes)
    try:p=qr.point(query.anchor)
    except KeyError:return LatentProjection('query_not_observed',**cost,refit_ms=ms)
    if q.wire()not in {e.packet for e in p.evidence}:return LatentProjection('query_packet_binding_mismatch',**cost,refit_ms=ms)
    points=tuple(v for r in regions for v in r.points)
    if {pin[2]for pin in p.pins}&{pin[2]for v in points for pin in v.pins}:return LatentProjection('query_actual_group_overlaps_support',**cost,refit_ms=ms)
    z,_=m.latent_prediction(np.asarray(p.coordinate)[None,:]);pred=m.right.predict(z);latent=tuple(map(float,z[0]));value=tuple(map(float,pred[0]));pins=tuple(sorted({q for v in (p,*points)for q in v.pins}));roles=tuple(sorted({q for v in(p,*points)for q in v.roles}))
    if len(body._journal)!=journal:return LatentProjection('group_or_owner_changed',**cost,refit_ms=ms)
    decision=sha256(encode(dict(version='goa.current-shared-latent-prediction.v1',proof=proof.proof_sha,query=exact_region_sha(qr),prediction=value,latent_candidate=latent,latent_rank=m.rank,unknown_B_complement=m.unknown_B_complement,pins=pins,roles=roles))).hexdigest()
    return LatentProjection('latent_numeric_prediction_only',value,pins,roles,decision,**cost,refit_ms=ms,latent_candidate=latent,latent_rank=m.rank,unknown_B_complement=m.unknown_B_complement)
