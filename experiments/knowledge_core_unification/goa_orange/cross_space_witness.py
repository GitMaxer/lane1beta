"""Independent target-context witness gate for candidate-only atlas maps.

A geometry projection cannot know a previously unseen contextual exception.
An explicit, source-qualified partial HKB observation can falsify it. This
module never treats a compatible partial observation as full truth. Keep
observed coordinates and unobserved projected coordinates separate. No
search for witnesses, HKB writes, native execution or decoder changes.
"""
from __future__ import annotations

from dataclasses import dataclass,field

import numpy as np

from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,require
from .cross_space import Atlas,Receipt,_coordinate,_vec
from .cross_space_robust import ConsensusMap,project_consensus_current
from .exact_scope import owner_matches


@dataclass(frozen=True)
class WitnessRequest:
    anchor: str
    labels: tuple[str,...]
    packet: bytes


@dataclass(frozen=True)
class WitnessAssessment:
    status: str
    anchor: str
    observed_labels: tuple[str,...]=()
    observed_coordinate: tuple[float,...]=()
    candidate_labels: tuple[str,...]=()
    candidate_coordinate: tuple[float,...]=()
    residual_by_label: tuple[tuple[str,float],...]=()
    source_map_pins: tuple=()
    witness_pins: tuple=()
    typed_roles: tuple=()
    witness: Receipt | None=None
    atlas_digest: str | None=None
    map_digest: str | None=None
    execution_permitted: bool=field(default=False,init=False)


@dataclass(frozen=True)
class WitnessBatch:
    map_status: str
    outcomes: tuple[WitnessAssessment,...]
    map_hkb_calls: int
    witness_hkb_calls: int
    witness_inspected: int
    witness_packet_bytes: int
    witness_frame_bytes: int
    execution_permitted: bool=field(default=False,init=False)


def witness_priority(atlas,map_):
    """FIT-only probe priority: residual energy in known withheld anchors.

    This is only a request suggestion, not a decision or a new fact. No
    calibration, held target, extra source read or predicted true label used.
    Ties fall deterministically into existing target chart label order.
    """
    require(type(atlas) is Atlas and type(map_) is ConsensusMap and getattr(map_,"namespace",None)==atlas.namespace,"typed same-namespace atlas/map")
    m=map_.base
    a,b=atlas.region(m.source),atlas.region(m.target)
    require((a.digest,b.digest)==(m.source_digest,m.target_digest),"map generation")
    score=np.zeros(len(b.spec.labels),dtype=np.float64)
    for k in map_.withheld_fit_anchors:
        x=np.asarray(m.apply(a.point(k).coordinate))
        y=np.asarray(b.point(k).coordinate)
        score+=np.sum((x-y).reshape(-1,2)**2,axis=1)
    if map_.withheld_fit_anchors:
        score/=len(map_.withheld_fit_anchors)
    order=sorted(range(len(score)),key=lambda i:(-score[i],i))
    return tuple((b.spec.labels[i],float(score[i])) for i in order)


def _signature(region,anchors):
    return {(r[3],r[4],r[6]) for k in anchors for r in region.point(k).roles}


def witness_current(body,atlas,map_,requests,*,tolerance=.045):
    """One explicit independent witness packet per projected entity.

    Request location and roles must match the target chart (no cross-role
    coercion). The requested facet subset must be exactly what the actual
    observed read supplies, avoiding a hidden full target read. HKB source
    groups cannot duplicate map FIT/CAL/withheld or source-point groups.
    If no witness or conflicting witness, fail closed. Compatible partial
    witness qualifies *only* its observed facets; other coordinates remain
    separately labeled, inferred, and unqualified. Full witness consumes
    one query as well and is always preferable when actually obtainable.
    """
    require(type(body) is KnowledgeBody and type(atlas) is Atlas
            and type(map_) is ConsensusMap and type(requests) is tuple
            and 0<len(requests)<=128 and all(type(r) is WitnessRequest for r in requests)
            and len({r.anchor for r in requests})==len(requests)
            and isinstance(tolerance,(float,int)) and np.isfinite(tolerance) and tolerance>0,
            "bounded typed witness policy")
    if not owner_matches(body,atlas)or getattr(map_,"namespace",None)!=atlas.namespace:
        return WitnessBatch("foreign_owner_namespace",tuple(WitnessAssessment("foreign_owner_namespace",r.anchor)for r in requests),0,0,0,0,0)
    base=map_.base
    a,b=atlas.region(base.source),atlas.region(base.target)
    labels=b.spec.labels
    for request in requests:
        require(type(request.anchor) is str and type(request.labels) is tuple
                and 0<len(request.labels)<=len(labels)
                and len(set(request.labels))==len(request.labels)
                and set(request.labels)<=set(labels) and type(request.packet) is bytes,
                "explicit target facet subset")
    require(sum(len(r.packet) for r in requests)<=4<<20,"witness packet budget")
    original=project_consensus_current(body,atlas,map_,tuple(r.anchor for r in requests))
    outcomes=[]; cache={}
    if not original.points:
        return WitnessBatch(original.status,tuple(WitnessAssessment(original.status,r.anchor)
             for r in requests),original.hkb_calls,0,0,0,0)
    signature=_signature(b,map_.all_fit_anchors+base.validation_anchors)
    for request,p in zip(requests,original.points,strict=True):
        common=dict(source_map_pins=p.pins,typed_roles=p.typed_roles,
                    atlas_digest=p.atlas_digest,map_digest=p.map_digest)
        if p.status!="candidate_only":
            outcomes.append(WitnessAssessment(p.status,p.anchor,**common))
            continue
        if len(signature)!=1:
            outcomes.append(WitnessAssessment("heterogeneous_target_roles",p.anchor,**common))
            continue
        q=Query.parse(request.packet)
        if ((q.scope,q.context,q.time)!=(b.spec.scope,b.spec.context,b.spec.time)
            or len(q.orientations)!=1 or q.uncertain):
            outcomes.append(WitnessAssessment("witness_wrong_context",p.anchor,**common))
            continue
        o=q.orientations[0]
        if (o.predicate,o.from_role,o.to_role) not in signature:
            outcomes.append(WitnessAssessment("witness_wrong_roles",p.anchor,**common))
            continue
        raw=q.wire()
        if raw not in cache:
            cache[raw]=Receipt(raw,body.read(raw))
        r=cache[raw]
        frame=r.frame
        common.update(witness_pins=frame.pins,witness=r,
                      typed_roles=tuple(sorted(set(p.typed_roles)|{r.roles})))
        if frame.status!="observed":
            outcomes.append(WitnessAssessment("witness_"+frame.status,p.anchor,**common))
            continue
        if frame.anchor!=p.anchor or frame.identity!=p.identity:
            outcomes.append(WitnessAssessment("witness_identity_mismatch",p.anchor,**common))
            continue
        # The exact read may have more (or fewer) fields than requested.
        # Decline it rather than silently using hidden extra target geometry.
        if {facet[0] for facet in frame.facets}!=set(request.labels):
            outcomes.append(WitnessAssessment("witness_facet_scope_mismatch",p.anchor,**common))
            continue
        if {pin[2] for pin in frame.pins}&{pin[2] for pin in p.pins}:
            outcomes.append(WitnessAssessment("witness_nonindependent_groups",p.anchor,**common))
            continue
        observed,status=_coordinate(frame,request.labels)
        if observed is None:
            outcomes.append(WitnessAssessment("witness_"+status,p.anchor,**common))
            continue
        pred=np.asarray(p.coordinate).reshape(-1,2)
        obs=np.asarray(observed).reshape(-1,2)
        residual=tuple((label,float(np.linalg.norm(obs[j]-pred[labels.index(label)])))
                       for j,label in enumerate(request.labels))
        remaining=tuple(label for label in labels if label not in request.labels)
        if any(value>tolerance for _,value in residual):
            # Preserve the measured observation, but withhold inferred
            # coordinates on all other facets; never repair the HKB facts.
            outcomes.append(WitnessAssessment("witness_context_conflict",p.anchor,
                            request.labels,observed,residual_by_label=residual,**common))
        else:
            unobserved=_vec(np.asarray([pred[labels.index(label)] for label in remaining]).reshape(-1))
            status="partial_witness_consistent" if remaining else "full_witness_consistent"
            outcomes.append(WitnessAssessment(status,p.anchor,request.labels,observed,
                            remaining,unobserved,residual,**common))
    return WitnessBatch(original.status,tuple(outcomes),original.hkb_calls,len(cache),
                        sum(r.frame.inspected for r in cache.values()),
                        sum(len(r.packet) for r in cache.values()),
                        sum(len(r.frame.wire()) for r in cache.values()))
