"""Current source-qualified shared-anchor plan and selected map proof.

No target read for source-only planning. Actual target packets are
explicitly supplied only for the selected anchors. All current source
receipts requalified before an actual numerical prediction; no
persistent source authority, graph, or HKB write.
"""
from dataclasses import dataclass,field,replace
from hashlib import sha256
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,encode
from .cross_space import RegionSpec,Region,extract
from .exact_scope import exact_region_equal,exact_region_sha
from .shared_anchor_acquisition import AnchorPlan,select_shared_anchors
from .support_composition_hkb import ChartAnchor,CompQuery,CompositionProof,acquire_composition_hkb,project_composition_current,CompositionProjection

@dataclass(frozen=True)
class CandidateAnchor:
    anchor:str
    caller_group:int
    context:int
    ordinal:int
    packet:bytes

@dataclass(frozen=True)
class SharedPlanProof:
    namespace:str
    source:Region
    candidates:tuple[CandidateAnchor,...]
    plan:AnchorPlan
    strategy:str
    quota:int
    seed:int
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class PlanAcquisition:
    status:str
    proof:SharedPlanProof|None=None
    hkb_calls:int=0
    hkb_inspected:int=0
    receipt_bytes:int=0
    selection_ms:float=0.
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class SharedCompositionProof:
    plan:SharedPlanProof
    composition:CompositionProof
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class SharedCompositionAcquisition:
    status:str
    proof:SharedCompositionProof|None=None
    plan_calls:int=0
    composition_calls:int=0
    plan_receipt_bytes:int=0
    composition_receipt_bytes:int=0
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class SharedPrediction:
    status:str
    projection:CompositionProjection|None=None
    plan_calls:int=0
    composition_calls:int=0
    plan_receipt_bytes:int=0
    composition_receipt_bytes:int=0
    decision_sha:str|None=None
    execution_permitted:bool=field(default=False,init=False)

def _scope(spec,candidates):
    if type(spec)is not RegionSpec or type(candidates)is not tuple or not 1<=len(candidates)<=4096 or any(type(v)is not CandidateAnchor or type(v.anchor)is not str or not v.anchor or type(v.caller_group)is not int or type(v.context)is not int or type(v.ordinal)is not int or v.ordinal<0 or type(v.packet)is not bytes for v in candidates):raise ValueError('explicit bounded source candidate records')
    if len({v.anchor for v in candidates})!=len(candidates):raise ValueError('duplicate candidate anchor')
    roles=set();packets=[]
    for v in candidates:
        q=Query.parse(v.packet)
        if (q.scope,q.context,q.time)!=(spec.scope,spec.context,spec.time)or len(q.orientations)!=1 or q.uncertain:raise ValueError('wrong typed source scope')
        o=q.orientations[0]
        if o.confidence<=0:raise ValueError('uncertain source orientation')
        roles.add((o.predicate,o.from_role,o.to_role));packets.append(q.wire())
    if len(roles)!=1 or len(set(packets))!=len(packets)or not set(packets)<=set(Query.parse(p).wire()for p in spec.packets):raise ValueError('ambiguous or out-of-scope candidate packet')
    return replace(spec,packets=tuple(sorted(packets)))

def _fit_source_plan(region,candidates,strategy,quota,seed):
    points={p.anchor:p for p in region.points};alias={};coords=[]
    if set(points)!={v.anchor for v in candidates}:raise ValueError('unobserved candidate scope')
    for v in candidates:
        p=points[v.anchor];raw=Query.parse(v.packet).wire()
        if raw not in {e.packet for e in p.evidence}:raise ValueError('candidate packet/frame binding')
        for pin in p.pins:
            g=pin[2]
            if g in alias and alias[g]!=v.caller_group:raise ValueError('declared groups alias same actual source group')
            alias[g]=v.caller_group
        coords.append(p.coordinate)
    return select_shared_anchors(np.asarray(coords),tuple(v.anchor for v in candidates),tuple(v.caller_group for v in candidates),tuple(v.context for v in candidates),tuple(v.ordinal for v in candidates),strategy=strategy,quota=quota,seed=seed)

def acquire_shared_plan_hkb(body,spec,candidates,*,strategy='medoid',quota=1,seed=0):
    if type(body)is not KnowledgeBody:return PlanAcquisition('invalid_owner')
    try:s=_scope(spec,candidates)
    except (ValueError,TypeError,AttributeError):return PlanAcquisition('invalid_candidate_inventory')
    journal=len(body._journal);atlas=extract(body,(s,));r=atlas.region(s.key);cost=dict(hkb_calls=atlas.hkb_calls,hkb_inspected=atlas.hkb_inspected,receipt_bytes=atlas.receipt_bytes)
    try:p=_fit_source_plan(r,candidates,strategy,quota,seed)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError):return PlanAcquisition('candidate_or_selection_refused',**cost)
    if len(body._journal)!=journal:return PlanAcquisition('group_or_owner_changed',**cost)
    return PlanAcquisition('source_plan_only',SharedPlanProof(atlas.namespace,r,candidates,p,strategy,quota,seed),**cost,selection_ms=p.elapsed_ms)

def qualify_shared_plan_current(body,proof):
    if type(body)is not KnowledgeBody or type(proof)is not SharedPlanProof or body._owner.namespace!=proof.namespace or type(proof.source)is not Region or type(proof.plan)is not AnchorPlan:return PlanAcquisition('foreign_or_invalid_plan')
    try:
        s=_scope(proof.source.spec,proof.candidates)
        if s!=proof.source.spec:return PlanAcquisition('invalid_exact_candidate_scope')
    except (ValueError,TypeError,AttributeError):return PlanAcquisition('invalid_candidate_inventory')
    journal=len(body._journal);atlas=extract(body,(s,));r=atlas.region(s.key);cost=dict(hkb_calls=atlas.hkb_calls,hkb_inspected=atlas.hkb_inspected,receipt_bytes=atlas.receipt_bytes)
    if not exact_region_equal(r,proof.source):return PlanAcquisition('stale_candidate_scope',**cost)
    try:p=_fit_source_plan(r,proof.candidates,proof.strategy,proof.quota,proof.seed)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError):return PlanAcquisition('selection_refused',**cost)
    if replace(p,elapsed_ms=0.)!=replace(proof.plan,elapsed_ms=0.):return PlanAcquisition('forged_or_changed_plan',**cost)
    if len(body._journal)!=journal:return PlanAcquisition('group_or_owner_changed',**cost)
    return PlanAcquisition('source_plan_current',proof,**cost,selection_ms=p.elapsed_ms)

def _selected_inventory(plan,route,fit):
    if type(plan)is not SharedPlanProof or type(plan.plan)is not AnchorPlan or type(route)is not tuple or not route or type(fit)is not tuple or any(type(v)is not ChartAnchor for v in fit)or len({v.anchor for v in fit})!=len(fit)or {v.anchor for v in fit}!=set(plan.plan.selected):raise ValueError('only exact planned target anchors')
    by={v.anchor:v for v in plan.candidates}
    for v in fit:
        packets=dict(v.packets)
        if len(packets)!=len(v.packets)or set(packets)!=set(route)or v.anchor not in by or v.caller_group!=by[v.anchor].caller_group or Query.parse(packets[route[0]]).wire()!=Query.parse(by[v.anchor].packet).wire():
            raise ValueError('wrong selected source/target binding')

def _same_source_schema(plan,spec):
    a=plan.source.spec
    return type(spec)is RegionSpec and (a.key,a.scope,a.context,a.time,a.labels)==(spec.key,spec.scope,spec.context,spec.time,spec.labels)

def bind_shared_composition_hkb(body,plan,specs,route,fit,cal,*,kind='affine',rank=2,tolerance=.03):
    if type(body)is not KnowledgeBody or type(plan)is not SharedPlanProof or body._owner.namespace!=plan.namespace:return SharedCompositionAcquisition('foreign_or_invalid_plan')
    try:
        _selected_inventory(plan,route,fit)
        if type(specs)is not tuple or not specs or not _same_source_schema(plan,specs[0]):raise ValueError('planned source chart schema mismatch')
    except (ValueError,TypeError,AttributeError):return SharedCompositionAcquisition('invalid_selected_target_inventory')
    journal=len(body._journal);q=qualify_shared_plan_current(body,plan)
    if q.status!='source_plan_current':return SharedCompositionAcquisition(q.status,plan_calls=q.hkb_calls,plan_receipt_bytes=q.receipt_bytes)
    a=acquire_composition_hkb(body,specs,route,fit,cal,mode='common',kind=kind,rank=rank,seed=plan.seed,tolerance=tolerance)
    cost=dict(plan_calls=q.hkb_calls,composition_calls=a.hkb_calls,plan_receipt_bytes=q.receipt_bytes,composition_receipt_bytes=a.receipt_bytes)
    if len(body._journal)!=journal:return SharedCompositionAcquisition('group_or_owner_changed',**cost)
    if a.proof is None:return SharedCompositionAcquisition(a.status,**cost)
    return SharedCompositionAcquisition('planned_prediction_model_only',SharedCompositionProof(plan,a.proof),**cost)

def project_shared_composition_current(body,proof,query):
    if type(body)is not KnowledgeBody or type(proof)is not SharedCompositionProof or type(proof.composition)is not CompositionProof or type(query)is not CompQuery:return SharedPrediction('invalid_composition_proof')
    try:
        _selected_inventory(proof.plan,proof.composition.route,proof.composition.fit)
        if not proof.composition.support or not _same_source_schema(proof.plan,proof.composition.support[0].spec):raise ValueError('planned source chart schema mismatch')
    except (ValueError,TypeError,AttributeError):return SharedPrediction('invalid_selected_target_inventory')
    if proof.composition.mode!='common'or proof.composition.namespace!=proof.plan.namespace:return SharedPrediction('invalid_composed_plan_binding')
    journal=len(body._journal);q=qualify_shared_plan_current(body,proof.plan)
    if q.status!='source_plan_current':return SharedPrediction(q.status,plan_calls=q.hkb_calls,plan_receipt_bytes=q.receipt_bytes)
    a=project_composition_current(body,proof.composition,query);cost=dict(plan_calls=q.hkb_calls,composition_calls=a.hkb_calls,plan_receipt_bytes=q.receipt_bytes,composition_receipt_bytes=a.receipt_bytes)
    if len(body._journal)!=journal:return SharedPrediction('group_or_owner_changed',**cost)
    if a.status!='numeric_prediction_only':return SharedPrediction(a.status,**cost)
    digest=sha256(encode(dict(version='goa.shared-anchor-current-prediction.v1',namespace=proof.plan.namespace,candidate_scope=exact_region_sha(proof.plan.source),plan=proof.plan.plan.selection_sha,prediction=a.decision_sha))).hexdigest()
    return SharedPrediction('planned_numeric_prediction_only',a,**cost,decision_sha=digest)
