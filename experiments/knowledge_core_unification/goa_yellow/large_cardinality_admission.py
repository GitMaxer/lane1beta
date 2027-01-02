"""Explicit CPU-only large local cardinality admission, no automatic routing.

Direct typed subject requests only. No native readout authorization, pair
classification, or generic graph shape changes. Scalar work, not byte/time cap.
"""
from dataclasses import dataclass,replace
from .cognitive_types import CognitiveResult,GraphWork
from .extraction import (ExtractionBudget,GraphRequest,GraphView,ExtractionCost,
                         extract_view,matches_direct_view_request,StaleSnapshot)
from .hkb_direct import HKBReadBinding,_binding_current
from .large_cardinality_topology import large_cardinality_witness,MAX_LOCAL_ROWS,CONTRACT,MODE
from .cardinality_topology import CardinalityResult

PURPOSE='large_compatibility_cardinality_witness'
COST_SCOPE='pooled_current_large_cardinality_topology_independent_audit'
MAX_SEEDS=8
MAX_ROLES=16
DIGEST_MODES=('legacy','streaming')

@dataclass(frozen=True)
class LargeCardinalityIntent:
    request:GraphRequest
    max_local_rows:int
    compatibility_contract:str=CONTRACT
    digest_mode:str='legacy'
    max_serialized_view_bytes:int|None=None
    def __post_init__(self):
        if type(self.digest_mode) is not str or self.digest_mode not in DIGEST_MODES:
            raise ValueError('explicit legacy or streaming digest mode required')
        _validate_optional_byte_limit(self)
        q=self.request
        if (type(q) is not GraphRequest or type(self.max_local_rows) is not int or
                not 1<=self.max_local_rows<=MAX_LOCAL_ROWS or
                type(self.compatibility_contract) is not str or self.compatibility_contract!=CONTRACT or
                type(q.expected_scope_version) is not str or not q.expected_scope_version.strip() or
                not q.subjects or q.cue or len(q.subjects)>MAX_SEEDS or len(q.roles)>MAX_ROLES):
            raise ValueError('explicit pinned bounded direct typed request required')


def _validate_optional_byte_limit(intent):
    if intent.max_serialized_view_bytes is not None:
        if intent.digest_mode!='streaming':
            raise ValueError('canonical view byte limit requires explicit streaming mode')
        from .view_digest_byte_limit import validate_serialized_view_byte_limit
        validate_serialized_view_byte_limit(intent.max_serialized_view_bytes)


def _shape(cap,rows):
    # Deliberately retain original public limits; row/edge cap alone grows.
    return ExtractionBudget(max_work_units=cap,max_candidates=min(128,cap),max_seeds=min(MAX_SEEDS,cap),
                            max_roles=min(MAX_ROLES,cap),max_role_checks=cap,max_lookups=cap,max_rows=min(rows,cap),
                            max_edges=min(rows,cap),max_nodes=min(rows+1,cap+1))


def _actual_binding(binding,world):
    return type(binding) is HKBReadBinding and _binding_current(binding) and type(world) is binding.map_type


def _request_match(view,q,scope,available):
    # Bound metadata shapes before tuple comparison. Fixed pin/shape checks +
    # reserved comparisons for all request and producer role/seed entries.
    # This charge is independent of the later slot/row re-verification.
    if available<32:return False,'request_binding_budget',0
    if (type(view) is not GraphView or type(view.roles) is not tuple or type(view.seeds) is not tuple or
            len(view.roles)>MAX_ROLES or len(view.seeds)>MAX_SEEDS):return False,'malformed_request_view_shape',32
    charge=32+len(q.roles)+len(q.subjects)+len(view.roles)+len(view.seeds)
    if charge>available:return False,'request_binding_budget',32
    if not matches_direct_view_request(view,q,scope):return False,'foreign_requested_view',charge
    return True,'request_bound',charge


def read_large_cardinality(world,intent,*,budget:int,cap:int,binding,navigation=None,audit_mode='metered',build_mode='exact'):
    """Called only by explicit public dispatch after resource cap calculation."""
    if type(intent) is not LargeCardinalityIntent or type(budget) is not int or type(cap) is not int or not 0<=cap<=budget:
        raise ValueError('explicit intent and resource-adjusted budget required')
    if type(intent.digest_mode) is not str or intent.digest_mode not in DIGEST_MODES:
        raise ValueError('explicit legacy or streaming digest mode required')
    _validate_optional_byte_limit(intent)
    q=intent.request;owner=q.owner;generation=q.generation;context=q.context;scope=q.expected_scope_version
    work=GraphWork();view=None;verified=None;audit=None
    def finish(status,reason,result=None,cert=False):
        if work.total>cap:raise AssertionError('large cardinality exceeds cap')
        publish_verified,publish_audit=verified,audit
        if cert and (not _actual_binding(binding,world) or world.version!=generation or world.scope_versions.get(context)!=scope):
            status,reason,result,cert='refused','final_binding_or_snapshot_changed',None,False
            publish_verified=publish_audit=None
        # Never publish a producer view if admission/verification/optimization
        # failed. A valid foreign view can be current but not the requested one.
        published=view if cert else None
        digest=None
        if published is not None:
            if intent.digest_mode=='streaming':
                # Explicit memory-priority serializer, same canonical digest.
                # Shared GraphView property and existing logical work remain
                # unchanged. Optional canonical view byte acceptance is not
                # a query memory/time cap or a native action.
                try:
                    if intent.max_serialized_view_bytes is None:
                        from .view_digest_stream import stream_view_digest
                        digest=stream_view_digest(published,'lazy_fields')
                    else:
                        from .view_digest_byte_limit import (bounded_view_digest,
                            DigestByteReceipt,SerializedViewByteLimitExceeded)
                        try:
                            receipt=bounded_view_digest(published,max_serialized_bytes=intent.max_serialized_view_bytes)
                        except SerializedViewByteLimitExceeded:
                            # Exact view UTF-8 acceptance bound only. No
                            # partial digest/result/current-view receipt.
                            status,reason,result,cert='refused','serialized_view_byte_limit',None,False
                            published=publish_verified=publish_audit=None;digest=None
                        else:
                            if (type(receipt) is not DigestByteReceipt or type(receipt.max_serialized_bytes) is not int
                                    or receipt.max_serialized_bytes!=intent.max_serialized_view_bytes
                                    or type(receipt.serialized_bytes) is not int
                                    or not 1<=receipt.serialized_bytes<=intent.max_serialized_view_bytes):
                                raise ValueError('invalid canonical byte receipt')
                            digest=receipt.digest
                    if cert and (type(digest) is not str or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest)):
                        raise ValueError('invalid canonical digest shape')
                except (ImportError,ValueError,TypeError):
                    # No fallback to whole-view allocation on streaming fault.
                    status,reason,result,cert='refused','streaming_digest_unavailable',None,False
                    published=publish_verified=publish_audit=None;digest=None
            else:digest=published.view_digest
        return CognitiveResult(PURPOSE,owner,generation,context,budget,cap,status,reason,result,
            digest,work,independently_certified=cert,
            query_view=published,pair_evidence=None,view_verification=publish_verified,audit_receipt=publish_audit,cost_scope=COST_SCOPE)
    if not _actual_binding(binding,world):return finish('refused','large_cardinality_requires_actual_binding')
    if world.version!=generation or world.scope_versions.get(context)!=scope:return finish('refused','stale_requested_scope')
    if navigation is not None or audit_mode!='metered' or build_mode!='exact':return finish('refused','large_cardinality_requires_direct_metered_graph_free_request')
    if cap==0:return finish('unresolved','resource_or_work_budget')
    eb=_shape(cap//3,intent.max_local_rows)
    if len(q.roles)>eb.max_roles or len(q.subjects)>eb.max_seeds:return finish('unresolved','insufficient_shape_budget')
    try:view=extract_view(world,q,eb,owner=owner)
    except StaleSnapshot:return finish('refused','stale_view_request')
    except (ValueError,TypeError,AttributeError):
        # An exception may occur after partial setup/row work; no exact
        # receipt returned. Conservatively charge the full extraction grant.
        work=replace(work,extraction=eb.max_work_units)
        return finish('refused','invalid_extraction')
    # A trusted producer reports exact work. Do not accept malformed or
    # over-allowance receipts; on fault conservatively charge the allocation.
    if (type(view) is not GraphView or type(view.cost) is not ExtractionCost or
            not 0<=view.cost.work_units<=eb.max_work_units):
        work=replace(work,extraction=eb.max_work_units)
        return finish('refused','invalid_extraction_charge')
    work=replace(work,extraction=view.cost.work_units)
    match,reason,charge=_request_match(view,q,scope,cap-work.total)
    work=replace(work,grouping_work=charge)
    if not match:return finish('refused_or_unresolved',reason)
    if not view.complete:return finish('unresolved','incomplete_current_view')
    vb=_shape(min(cap-work.total,cap//3+eb.max_work_units-work.extraction),intent.max_local_rows)
    grant=cap-work.total
    out=large_cardinality_witness(world,view,vb,owner=owner,total_budget=grant,
            max_local_rows=intent.max_local_rows,compatibility_contract=intent.compatibility_contract)
    if type(out) is not CardinalityResult or not 0<=out.work<=grant:
        work=replace(work,search=grant)
        return finish('refused','invalid_cardinality_charge')
    verified=out.verification;audit=out.audit
    work=replace(work,verification=out.verification_work,grouping_work=work.grouping_work+out.preparation_work,
                 search=out.solver_work,witness_audit_work=out.audit_work)
    if not out.independently_optimal:return finish('refused_or_unresolved','large_cardinality:'+out.reason)
    # Bind exact result pins independently from the producer view. Result
    # metadata checks are prepaid by the fixed request-binding charge.
    if ((out.owner,out.generation,out.scope,out.scope_version,out.compatibility_contract,out.mode,out.budget,out.epistemic_kind)!=(owner,generation,context,scope,intent.compatibility_contract,MODE,grant,'compatibility_cardinality_witness')
            or type(out.witness) is not tuple or type(out.cardinality) is not int or out.cardinality!=len(out.witness)
            or out.cardinality>len(view.edges) or out.verification is None or not out.verification.ok):
        verified=audit=None
        return finish('refused','foreign_cardinality_result')
    return finish(PURPOSE,out.reason,out,True)
