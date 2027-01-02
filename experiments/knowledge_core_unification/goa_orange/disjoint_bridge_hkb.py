"""Strict actual HKB no-direct-pair bridge support proof.

The only FIT inventory consists of explicit A-B and B-C paired
anchors in disjoint declared AND actual source-group supports.
No A-C paired FIT anchors admitted; CAL A-C observations evaluate
an already fitted map, not training. Learned numerical predictions
are not verified facts. No graph/native/HKB writes.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode
from .exact_scope import exact_region_sha
from .support_composition_hkb import (
    ChartAnchor,CompQuery,CompositionProof,CompositionProjection,
    acquire_composition_hkb,project_composition_current
)

@dataclass(frozen=True)
class DisjointBridgeProof:
    composition:CompositionProof
    anchor_sets:tuple
    declared_groups:tuple
    actual_groups:tuple
    bridge_sha:str
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class BridgeAcquisition:
    status:str
    proof:DisjointBridgeProof|None=None
    hkb_calls:int=0
    hkb_inspected:int=0
    receipt_bytes:int=0
    fit_ms:float=0.
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class BridgeProjection:
    status:str
    projection:CompositionProjection|None=None
    decision_sha:str|None=None
    hkb_calls:int=0
    hkb_inspected:int=0
    receipt_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)

def _declared(route,fit):
    if (type(route)is not tuple or len(route)!=3 or len(set(route))!=3 or any(type(i)is not int for i in route)
        or type(fit)is not tuple or any(type(v)is not ChartAnchor or type(v.anchor)is not str or not v.anchor or type(v.caller_group)is not int or type(v.packets)is not tuple for v in fit)
        or len({v.anchor for v in fit})!=len(fit)):raise ValueError('explicit two-hop FIT inventory')
    edges=(set(route[:2]),set(route[1:]));anchor=[[],[]];groups=[set(),set()]
    for v in fit:
        if len(v.packets)!=2 or any(type(p)is not tuple or len(p)!=2 or type(p[0])is not int or type(p[1])is not bytes for p in v.packets):raise ValueError('exact paired observed packet only')
        ids={i for i,_ in v.packets}
        if ids not in edges:raise ValueError('no direct A-C or triple FIT anchor admissible')
        j=edges.index(ids);anchor[j].append(v.anchor);groups[j].add(v.caller_group)
    if any(len(g)<3 for g in groups)or groups[0]&groups[1]:raise ValueError('declared groups must be independent across hops')
    return tuple(tuple(sorted(v))for v in anchor),tuple(tuple(sorted(v))for v in groups)

def _actual(proof,anchors):
    out=[]
    for group in anchors:
        keys=set(group);pins={p[2]for r in proof.support for v in r.points if v.anchor in keys for p in v.pins}
        if not pins:raise ValueError('actual paired source groups missing')
        out.append(tuple(sorted(pins)))
    if set(out[0])&set(out[1]):raise ValueError('actual source dependency crosses bridge FIT cohorts')
    return tuple(out)

def _digest(proof,anchors,declared,actual):
    return sha256(encode(dict(version='goa.disjoint-current-bridge.v1',namespace=proof.namespace,route=proof.route,model=proof.model.digest,fit_anchor_sets=anchors,declared_group_sets=declared,actual_group_sets=actual,support=tuple(exact_region_sha(r)for r in proof.support)))).hexdigest()

def acquire_disjoint_bridge_hkb(body,specs,route,fit,cal,*,kind='affine',rank=2,tolerance=.03):
    if type(body)is not KnowledgeBody:return BridgeAcquisition('invalid_owner')
    try:anchors,declared=_declared(route,fit)
    except (ValueError,TypeError):return BridgeAcquisition('invalid_disjoint_fit_inventory')
    a=acquire_composition_hkb(body,specs,route,fit,cal,mode='independent',kind=kind,rank=rank,tolerance=tolerance)
    cost=dict(hkb_calls=a.hkb_calls,hkb_inspected=a.hkb_inspected,receipt_bytes=a.receipt_bytes,fit_ms=a.fit_ms)
    if a.proof is None:return BridgeAcquisition(a.status,**cost)
    try:actual=_actual(a.proof,anchors);digest=_digest(a.proof,anchors,declared,actual)
    except (ValueError,TypeError,AttributeError):return BridgeAcquisition('actual_fit_group_dependency_refused',**cost)
    return BridgeAcquisition('disjoint_prediction_model_only',DisjointBridgeProof(a.proof,anchors,declared,actual,digest),**cost)

def project_disjoint_bridge_current(body,proof,query):
    if type(body)is not KnowledgeBody or type(proof)is not DisjointBridgeProof or type(proof.composition)is not CompositionProof or body._owner.namespace!=proof.composition.namespace or type(query)is not CompQuery:return BridgeProjection('foreign_or_invalid_proof')
    p=proof.composition
    try:
        if p.mode!='independent':raise ValueError('wrong support mode')
        anchors,declared=_declared(p.route,p.fit);actual=_actual(p,anchors);digest=_digest(p,anchors,declared,actual)
        if (anchors,declared,actual,digest)!=(proof.anchor_sets,proof.declared_groups,proof.actual_groups,proof.bridge_sha):raise ValueError('forged disjoint source binding')
    except (ValueError,TypeError,AttributeError):return BridgeProjection('invalid_disjoint_fit_proof')
    out=project_composition_current(body,p,query);cost=dict(hkb_calls=out.hkb_calls,hkb_inspected=out.hkb_inspected,receipt_bytes=out.receipt_bytes)
    if out.status!='numeric_prediction_only':return BridgeProjection(out.status,**cost)
    result=sha256(encode(dict(version='goa.disjoint-current-bridge-prediction.v1',bridge=digest,prediction=out.decision_sha))).hexdigest()
    return BridgeProjection('disjoint_numeric_prediction_only',out,result,**cost)
