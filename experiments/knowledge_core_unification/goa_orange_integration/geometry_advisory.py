"""Public readout-neutral geometry advisory; external HKB is not native authority."""
from dataclasses import dataclass,field,asdict,is_dataclass
from hashlib import sha256
import numpy as np
from ..hkb.contract import Query,encode
from .current_geometry_batch import (CompactMixedPlan,PhaseRankPlan,PhasePairPlan,MultiScopePhasePlan,execute_current_geometry_batch)

@dataclass(frozen=True)
class GeometryAdvisory:
    status:str
    wire:bytes
    batch:object
    external_geometry_only:bool=field(default=True,init=False)
    native_c_fingerprint:None=field(default=None,init=False)
    native_zap_pin:None=field(default=None,init=False)
    native_role_lease:None=field(default=None,init=False)
    physical_resonance_tick:None=field(default=None,init=False)
    source_authenticated:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def _declared_refs(plan):
    if type(plan)is CompactMixedPlan:
        refs=list(plan.candidates)
        for group in (plan.positive,*plan.exclusions):
            for c in group.comparisons:refs.extend((c.near,c.far))
            for b in group.balls:
                refs.append(b.center)
                if b.radius_from is not None:refs.append(b.radius_from)
        return tuple((plan.spec,r)for r in refs)
    if type(plan)is PhaseRankPlan:return tuple((plan.spec,r)for r in (plan.query,*plan.candidates))
    if type(plan)is PhasePairPlan:return ((plan.spec,plan.request),)
    if type(plan)is MultiScopePhasePlan:return tuple((a.spec,a.request)for a in plan.atoms)
    raise ValueError('unknown advisory plan')

def _cue_manifest(plans):
    out={};refs=[]
    for plan in plans:
        current=[]
        for spec,r in _declared_refs(plan):
            q=Query.parse(r.packet);wire=q.wire();query=sha256(wire).hexdigest();o=q.orientations[0]
            key=(spec.key,spec.scope,spec.context,spec.time,spec.labels,query,r.anchor,r.identity)
            if key not in out:
                row=dict(chart=spec.key,labels=spec.labels,query=query,scope=q.scope,context=q.context,time=q.time,
                    predicate=o.predicate,from_role=o.from_role,to_role=o.to_role,identity=o.identity,expected_anchor=r.anchor,expected_identity=r.identity,
                    external_hkb_cue64_sha=sha256(encode(q.cue64)).hexdigest(),cue_kind='external_hkb64_not_native_c',provenance=q.provenance)
                out[key]=(len(out),row)
            index=out[key][0]
            if index not in current:current.append(index)
        refs.append(tuple(current))
    return tuple(v[1]for v in out.values()),tuple(refs)

def _proof(p):
    if p is None:return None
    return dict(block=getattr(p,'block',None),query_sha=getattr(p,'query_sha',None),frame=p.frame_sha,status=p.status,pins=p.pins,role=p.role)

def _summarize(plan,result,proof_ref):
    if result is None:return dict(kind='phase_pair',status='refused',source_claim=None)
    if type(plan)is CompactMixedPlan:
        return dict(kind='compact_mixed',status=result.status,recipe=result.recipe_sha,model=result.model_sha,anchors=tuple(proof_ref(x)for x in result.anchors),
            rows=tuple(dict(anchor=r.anchor,identity=r.identity,state=r.state,reason=r.reason,source=proof_ref(r.source),precision=r.actual_precision,
                            bits=r.logical_bits,cell_binding=r.binding_sha,decision=r.decision_sha)for r in result.rows))
    if type(plan)is PhaseRankPlan:
        return dict(kind='phase_rank',status=result.status,recipe=result.recipe_sha,model=result.model_sha,decision=result.decision_sha,query_source=proof_ref(result.query_source),
            possible=result.possible,certified_prefix=result.certified_prefix,exact_topk=result.exact_topk,
            rows=tuple(dict(anchor=r.anchor,identity=r.identity,source=proof_ref(r.source),reason=r.reason,lower=r.lower,upper=r.upper,exact_score=r.exact_score,
                            precision=r.actual_depths,bits=r.logical_bits)for r in result.rows))
    if type(plan)is PhasePairPlan:
        return dict(kind='phase_pair',status='current_explicit_phase_pair',basis_a=result.basis_a_sha,basis_b=result.basis_b_sha,source=proof_ref(result.source),
            anchor=result.anchor,identity=result.identity,ratio=result.ratio,requested=result.requested_depths,actual=result.actual_depths,missing=result.missing_policy,
            independent_score=result.independent_score,shared_score=result.shared_score,cell_sha=sha256(result.cell_packet).hexdigest(),decision=result.binding_sha)
    if type(plan)is MultiScopePhasePlan:
        return dict(kind='multi_scope_phase',status=result.status,recipe=result.recipe_sha,model=result.model_sha,basis=result.basis_sha,source_sha=result.source_sha,
            convention=result.convention,planes=result.planes,reads=tuple(proof_ref(x)for x in result.reads),
            atoms=tuple(dict(names=a.names,scope=a.scope_sha,query=a.query_sha,anchor=a.anchor,identity=a.identity,basis=a.basis_sha,source=proof_ref(a.source),
                             requested=a.requested_depths,actual=a.actual_depths,ratio=a.ratio,cell_sha=sha256(a.cell_packet).hexdigest())for a in result.atoms),
            independent_score=result.independent_score,shared_score=result.shared_score,decision=result.decision_sha)
    raise ValueError('unknown advisory result')

def _advisory_from_batch(namespace,plans,batch):
    # Private shared canonical serialization; no caller-supplied result API.
    declared,refs=_cue_manifest(plans);proofs={}
    def proof_ref(p):
        v=_proof(p)
        if v is None:return None
        key=encode(v)
        if key not in proofs:proofs[key]=(len(proofs),v)
        return proofs[key][0]
    summary=tuple(dict(_summarize(p,r,proof_ref),declared_query_refs=q)for p,r,q in zip(plans,batch.results,refs,strict=True))if batch.results else ()
    doc=dict(version='goa.geometry-advisory.v1',namespace=namespace,status=batch.status,batch_binding=batch.binding_sha,
        declared_queries=declared,declared_plan_refs=refs,source_proofs=tuple(x[1]for x in proofs.values()),results=summary,actual_source_calls=batch.actual_calls,actual_source_bytes=batch.actual_source_bytes,
        native=dict(status='not_admitted_cross_source_native_boundary',native_c_fingerprint=None,native_zap_pin=None,native_role_lease=None,
                    physical_resonance_tick=None,source_association_verified=False,old_skill_current_positive=False),
        source_authenticated=False,execution_permitted=False)
    wire=encode(doc)
    if len(wire)>8<<20:raise ValueError('bounded geometry advisory bytes')
    return GeometryAdvisory(batch.status,wire,batch)

def issue_geometry_advisory(body,*,namespace,plans,max_reads=4096):
    batch=execute_current_geometry_batch(body,namespace=namespace,plans=plans,max_reads=max_reads)
    return _advisory_from_batch(namespace,plans,batch)

def verify_geometry_advisory(body,*,namespace,plans,wire,max_reads=4096):
    if type(wire)is not bytes or not 1<=len(wire)<=8<<20:raise ValueError('bounded advisory wire')
    # Never parse caller metadata for authorization. Reissue entire plan
    # from actual current source and compare canonical bytes.
    now=issue_geometry_advisory(body,namespace=namespace,plans=plans,max_reads=max_reads)
    return now if now.wire==wire else None

def full_batch_numeric_json(batch):
    # Diagnostic same-output full serialization. Bytes become hex;
    # all dataclass numeric values retained, no source authority.
    def clean(x):
        if is_dataclass(x):return clean(asdict(x))
        if type(x)is bytes:return x.hex()
        if type(x)is dict:return {k:clean(v)for k,v in x.items()}
        if type(x)in (tuple,list):return tuple(clean(v)for v in x)
        if isinstance(x,np.generic):return x.item()
        return x
    return encode(clean(batch))
