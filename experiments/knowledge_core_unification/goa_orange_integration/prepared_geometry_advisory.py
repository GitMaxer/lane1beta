"""Opt-in N45 numeric reuse for exact canonical G94 advisory issuance/verify.

No advisory wire or live source/native authority is memoized. The same G94
serializer runs on a freshly source-requalified G90 batch. The caller must
serialize the owner and plan declarations across each call. Default G94 is
unchanged; no caller-supplied batch, result, callback, or native cue accepted.
"""
from dataclasses import dataclass,field
from ..hkb.body import KnowledgeBody
from .geometry_advisory import GeometryAdvisory,_advisory_from_batch
from .prepared_geometry_batch import PreparedGeometryBatch,_plan_fingerprint


@dataclass(frozen=True)
class AdvisoryReuseStats:
    numeric_hits:int
    numeric_computations:int
    cached_plans:int
    cached_bytes_proxy:int
    actual_source_calls:int
    actual_source_bytes:int
    frame_serializations:int
    actual_source_inspected:int
    logical_calls:int
    logical_source_bytes:int
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class PreparedAdvisoryIssue:
    advisory:GeometryAdvisory
    reuse:AdvisoryReuseStats
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class PreparedAdvisoryVerification:
    matched:bool
    advisory:GeometryAdvisory|None
    reuse:AdvisoryReuseStats
    execution_permitted:bool=field(default=False,init=False)


def issue_prepared_geometry_advisory(body,*,namespace,plans,prepared,max_reads=4096):
    """Same G94 wire, additional detached numeric-path accounting only."""
    if type(body)is not KnowledgeBody or type(prepared)is not PreparedGeometryBatch:raise ValueError('exact owner-local prepared geometry batch required')
    owner=body._owner;journal=len(body._journal)
    # Exact N45 owner/preflight/caps and actual canonical Frame reads. No
    # arbitrary cached batch or caller result is accepted by this surface.
    p=prepared.execute(body,namespace=namespace,plans=plans,max_reads=max_reads)
    # Preflight already bounded these declarations. Guard across canonical
    # serialization as well as numeric calculation/source requalification.
    plan_tokens=tuple(_plan_fingerprint(namespace,max_reads,plan)for plan in plans)
    b=p.batch;out=_advisory_from_batch(namespace,plans,b)
    if plan_tokens!=tuple(_plan_fingerprint(namespace,max_reads,plan)for plan in plans):raise ValueError('prepared advisory plan changed during serialization')
    if body._owner is not owner or len(body._journal)!=journal:raise ValueError('current source changed during prepared advisory')
    stats=AdvisoryReuseStats(p.numeric_hits,p.numeric_computations,p.cached_plans,p.cached_bytes_proxy,b.actual_calls,b.actual_source_bytes,
                            b.frame_serializations,b.actual_source_inspected,b.logical_calls,b.logical_source_bytes)
    return PreparedAdvisoryIssue(out,stats)


def verify_prepared_geometry_advisory(body,*,namespace,plans,wire,prepared,max_reads=4096):
    if type(wire)is not bytes or not 1<=len(wire)<=8<<20:raise ValueError('bounded advisory wire')
    current=issue_prepared_geometry_advisory(body,namespace=namespace,plans=plans,prepared=prepared,max_reads=max_reads)
    matched=current.advisory.wire==wire
    # On a mismatch expose no freshly reissued advisory as acceptance of the
    # caller's old wire. Keep actual re-read/compute accounting only.
    return PreparedAdvisoryVerification(matched,current.advisory if matched else None,current.reuse)
