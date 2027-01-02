"""Explicit opt-in typed requests for existing external observer diagnostics.

No auto-dispatch from wire, registry/default native path, source mapping,
new scheduling, runtime hook or decoder. Actual current source reissue is
still performed by the chosen reviewed observer. Caller serializes the
external owner and the already-open actual stock receiver.
"""
from dataclasses import dataclass,field,fields
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from ..goa_orange_integration.geometry_advisory import issue_geometry_advisory
from ..goa_orange_integration.prepared_geometry_advisory import issue_prepared_geometry_advisory,AdvisoryReuseStats
from ..goa_orange_integration.prepared_geometry_batch import PreparedGeometryBatch,_plan_fingerprint,_PLAN_TYPES,PhaseBasis
from ..goa_orange_integration.current_geometry_batch import _raw_plan_bytes
from ..goa_orange_integration.current_fpe_alignment import FPEAnchorPair
from ..goa_orange_integration.observed_facet_bounds import FacetRequest
from ..goa_orange.cross_space import RegionSpec
from ..goa_orange_integration.current_contrastive_atlas import ContrastiveAtlasProof
from ..goa_orange_integration.current_contrastive_set import CurrentSetProof
from ..goa_orange_integration.directed_cell_advisory import VERSION as DIRECTED_VERSION
from ..goa_orange_integration.progressive_directed_advisory import VERSION as PROGRESSIVE_VERSION
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from .observer import _observer_request,_finish_current_observer,_COMMON_MISSING,IncomingReceiver,ObserverPreflight,require
from .contrastive_observer import inspect_current_contrastive_observer,ContrastiveObserverPreflight
from .union_contrastive_observer import inspect_union_current_contrastive_observer
from .directed_cell_observer import inspect_current_directed_cell_observer,DirectedCellObserverPreflight
from .progressive_directed_observer import inspect_current_progressive_observer,ProgressiveObserverPreflight
from ..goa_orange.current_report_relation_atlas import ReportEndpointRequest
from ..goa_orange.current_report_trajectory import _paths
from .compact_contextual_progressive_observer import (CompactContextualProgressiveObserverRequest,CompactContextualProgressiveObserverPreflight,
    inspect_current_compact_contextual_progressive_observer,VERSION as COMPACT_CONTEXTUAL_PROGRESSIVE_VERSION)
from .contextual_progressive_observer import (ContextualProgressiveObserverRequest,ContextualProgressiveObserverPreflight,
    inspect_current_contextual_progressive_observer,_parts as _context_parts,VERSION as CONTEXTUAL_PROGRESSIVE_VERSION)
from .compact_trajectory_observer import inspect_current_compact_trajectory_observer,CompactTrajectoryObserverPreflight,VERSION as COMPACT_TRAJECTORY_VERSION
from .reported_trajectory_observer import (inspect_current_reported_trajectory_observer,ReportedTrajectoryObserverPreflight,VERSION as TRAJECTORY_VERSION,
    inspect_current_captured_trajectory_observer,CapturedReportedTrajectoryObserverPreflight,CAPTURED_VERSION as CAPTURED_TRAJECTORY_VERSION)
from .calibrated_interval_observer import (inspect_current_calibrated_interval_observer,inspect_current_calibrated_progressive_observer,
    CalibratedIntervalObserverPreflight,FIXED_VERSION,PROGRESSIVE_VERSION as CALIBRATED_PROGRESSIVE_VERSION)

@dataclass(frozen=True)
class GeometryObserverRequest:
    namespace:str
    plans:tuple
    wire:bytes
    max_reads:int=4096

@dataclass(frozen=True)
class PreparedGeometryObserverRequest:
    namespace:str
    plans:tuple
    wire:bytes
    prepared:PreparedGeometryBatch
    max_reads:int=4096

@dataclass(frozen=True)
class ContrastiveObserverRequest:
    proof:ContrastiveAtlasProof|CurrentSetProof
    query:object
    candidates:tuple
    wire:bytes
    query_group:int|None=None
    max_reads:int=4096

@dataclass(frozen=True)
class UnionContrastiveObserverRequest:
    proof:CurrentSetProof
    query:object
    candidates:tuple
    wire:bytes
    query_group:int
    max_reads:int=4096

@dataclass(frozen=True)
class DirectedCellObserverRequest:
    proof:ContrastiveAtlasProof
    query:object
    candidates:tuple
    depths:tuple
    wire:bytes
    engine:str='fast'
    exact_anchors:tuple=()
    max_reads:int=4096

@dataclass(frozen=True)
class ProgressiveObserverRequest:
    proof:ContrastiveAtlasProof
    query:object
    candidates:tuple
    budget_bits:int
    wire:bytes
    policy:str='adaptive'
    engine:str='round'
    round_width:int=8
    max_depth:int=16
    stop_when_certified:bool=True
    max_reads:int=4096

@dataclass(frozen=True)
class CalibratedIntervalObserverRequest:
    proof:CurrentSetProof
    query:object
    candidates:tuple
    query_group:int
    depths:tuple
    wire:bytes
    engine:str='fast'
    source_engine:str='pooled'
    calibration_engine:str='union'
    exact_anchors:tuple=()
    max_reads:int=4096

@dataclass(frozen=True)
class CalibratedProgressiveObserverRequest:
    proof:CurrentSetProof
    query:object
    candidates:tuple
    query_group:int
    budget_bits:int
    wire:bytes
    policy:str='adaptive'
    round_width:int=8
    max_depth:int=16
    stop_when_converged:bool=True
    max_reads:int=4096

@dataclass(frozen=True)
class ReportedTrajectoryObserverRequest:
    namespace:str
    requests:tuple
    paths:tuple
    wire:bytes
    min_groups:int=2
    mode:str='integer_cached'
    max_reads:int=192

@dataclass(frozen=True)
class CapturedTrajectoryObserverRequest:
    namespace:str
    requests:tuple
    paths:tuple
    wire:bytes
    min_groups:int=2
    mode:str='integer_cached'
    max_reads:int=64

@dataclass(frozen=True)
class CompactCapturedTrajectoryObserverRequest:
    namespace:str
    requests:tuple
    paths:tuple
    wire:bytes
    replay_mode:str
    shared_inventory:bytes|None=None
    min_groups:int=2
    mode:str='integer_cached'
    max_reads:int=64

@dataclass(frozen=True)
class TypedObserverRequestCommitment:
    """Detached explicit request identity, not proof or source authorization.

    A caller may deliberately make a new commitment for a reviewed equivalent
    engine path. Never accepts an old commitment as a new explicit request.
    """
    digest:str
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class TypedObserverInspection:
    request_kind:str
    requested_engine:str
    expected_wire_version:str
    request_commitment_sha:str|None
    status:str
    canonical_reissue_matched:bool
    external_status:str|None
    advisory_sha:str|None
    external_source_calls:int
    external_source_bytes:int
    native:IncomingReceiver|None
    inspection:ObserverPreflight|ContrastiveObserverPreflight|DirectedCellObserverPreflight|ProgressiveObserverPreflight|CalibratedIntervalObserverPreflight|ReportedTrajectoryObserverPreflight|CapturedReportedTrajectoryObserverPreflight|CompactTrajectoryObserverPreflight|ContextualProgressiveObserverPreflight|CompactContextualProgressiveObserverPreflight|None
    prepared_reuse:AdvisoryReuseStats|None
    missing:tuple
    diagnostic_binding_sha:str
    boundary:str='independent_current_typed_observer_metadata_only'
    source_authenticated:bool=field(default=False,init=False)
    source_association_verified:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    old_skill_current_positive:bool=field(default=False,init=False)
    native_role_lease:None=field(default=None,init=False)
    actual_native_admission:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)
    physical_ticks_added:int=field(default=0,init=False)
    readout_changes:int=field(default=0,init=False)

def _request_kind(r):
    # Explicit exact type, never read caller wire to select a handler.
    t=type(r)
    if t is GeometryObserverRequest:return 'geometry','legacy','goa.geometry-advisory.v1'
    if t is PreparedGeometryObserverRequest:
        require(type(r.prepared)is PreparedGeometryBatch,'exact owner-local prepared geometry request')
        return 'geometry_prepared','prepared','goa.geometry-advisory.v1'
    if t is ContrastiveObserverRequest:
        require(type(r.proof)in (ContrastiveAtlasProof,CurrentSetProof),'exact contrastive proof type')
        require((r.query_group is None)if type(r.proof)is ContrastiveAtlasProof else(type(r.query_group)is int),'explicit raw/calibrated group policy')
        return ('contrastive_raw'if type(r.proof)is ContrastiveAtlasProof else'contrastive_calibrated'),'legacy','goa.contrastive-advisory.v1'
    if t is UnionContrastiveObserverRequest:
        require(type(r.proof)is CurrentSetProof and type(r.query_group)is int,'union requires exact calibrated proof and explicit group')
        return 'contrastive_calibrated_union','union','goa.contrastive-advisory.v1'
    if t is DirectedCellObserverRequest:
        require(type(r.proof)is ContrastiveAtlasProof and type(r.engine)is str and r.engine in ('fast','rational'),'exact directed proof and explicit reviewed engine')
        return 'directed_cell',r.engine,DIRECTED_VERSION
    if t is ProgressiveObserverRequest:
        require(type(r.proof)is ContrastiveAtlasProof and type(r.engine)is str and r.engine in ('round','step'),'exact progressive proof and explicit reviewed engine')
        return 'progressive_directed',r.engine,PROGRESSIVE_VERSION
    if t is CalibratedIntervalObserverRequest:
        require(type(r.proof)is CurrentSetProof and type(r.query_group)is int and type(r.engine)is str and r.engine in ('fast','rational')and
            type(r.source_engine)is str and r.source_engine in ('pooled','separate')and type(r.calibration_engine)is str and r.calibration_engine in ('legacy','union')and
            (r.source_engine!='pooled'or r.calibration_engine=='union'),'exact calibrated fixed request and reviewed source engine')
        return 'calibrated_interval',r.source_engine+':'+r.engine+':'+r.calibration_engine,FIXED_VERSION
    if t is CalibratedProgressiveObserverRequest:
        require(type(r.proof)is CurrentSetProof and type(r.query_group)is int,'exact calibrated progressive request')
        return 'calibrated_progressive','pooled:round',CALIBRATED_PROGRESSIVE_VERSION
    if t in (ContextualProgressiveObserverRequest,CompactContextualProgressiveObserverRequest):
        require(type(r.engine)is str and r.engine in ('single','multi','multi_orientation'),'explicit contextual progressive engine')
        if t is ContextualProgressiveObserverRequest:return 'contextual_progressive',r.engine,CONTEXTUAL_PROGRESSIVE_VERSION
        require(type(r.verification_mode)is str and r.verification_mode in ('reissue_compact','expand_compare','structured_reissue','structured_expand_compare'),'explicit compact contextual verification mode')
        return 'compact_contextual_progressive',r.engine+':'+r.verification_mode,COMPACT_CONTEXTUAL_PROGRESSIVE_VERSION
    if t is ReportedTrajectoryObserverRequest:
        require(type(r.mode)is str and r.mode in ('integer_cached','integer','direct'),'exact explicit trajectory numerical mode')
        return 'reported_metric_trajectory',r.mode,TRAJECTORY_VERSION
    if t is CapturedTrajectoryObserverRequest:
        require(type(r.mode)is str and r.mode in ('integer_cached','integer','direct'),'exact explicit captured trajectory numerical mode')
        return 'captured_reported_metric_trajectory',r.mode,CAPTURED_TRAJECTORY_VERSION
    if t is CompactCapturedTrajectoryObserverRequest:
        require(type(r.mode)is str and r.mode in ('integer_cached','integer','direct')and type(r.replay_mode)is str and
            r.replay_mode in ('supplied_inventory','local_replay')and (r.shared_inventory is not None)==(r.replay_mode=='supplied_inventory'),
            'explicit compact trajectory replay and numerical mode')
        if r.shared_inventory is not None:require(type(r.shared_inventory)is bytes and 1<=len(r.shared_inventory)<=8<<20,'bounded paid shared Frame input')
        return 'compact_captured_trajectory',r.mode+':'+r.replay_mode,COMPACT_TRAJECTORY_VERSION
    raise ValueError('explicit exact typed observer request required')

def _bounded_fingerprint(namespace,max_reads,value):
    # Existing N45 exact encoding is deliberately invoked only on bounded
    # raw values here, not on arbitrary oversized unvalidated tuples.
    count=0;volume=0
    def visit(x,level=0):
        nonlocal count,volume
        count+=1;require(level<=24 and count<=100000,'bounded typed request structure')
        t=type(x)
        if t is tuple:
            require(len(x)<=4096,'bounded typed request tuple')
            for z in x:visit(z,level+1)
        elif t in _PLAN_TYPES:
            for z in fields(x):visit(getattr(x,z.name),level+1)
        elif t is PhaseBasis:
            require(x.matrix.nbytes+x.bias.nbytes<=1<<20,'bounded typed phase basis')
            volume+=x.matrix.nbytes+x.bias.nbytes
        elif t is bytes:volume+=len(x)
        elif t is str:
            require(len(x)<=65536,'bounded typed request text');volume+=len(x.encode())
        elif t is int:require(x.bit_length()<=64,'bounded typed request integer')
        elif x is None or t in (bool,float):pass
        elif isinstance(x,np.generic)and x.dtype.kind in 'biuf':volume+=x.dtype.itemsize
        else:raise ValueError('unsupported exact typed request value')
        require(volume<=32<<20,'bounded typed request byte volume')
    visit(namespace);visit(value)
    return _plan_fingerprint(namespace,max_reads,value)

def commit_typed_observer_request(request):
    """Bounded raw request commitment, no source read or native metadata.

    It supplies an explicit selection on top of legacy same-output advisory
    formats. A commitment has no operational authority or trusted signature.
    """
    kind,engine,version=_request_kind(request);r=request
    require(type(r.max_reads)is int and 1<=r.max_reads<=4096,'bounded typed current read cap')
    require(type(r.wire)is bytes and 1<=len(r.wire)<=8<<20,'bounded typed observer wire')
    t=type(r)
    if t in (GeometryObserverRequest,PreparedGeometryObserverRequest):
        require(type(r.plans)is tuple and 1<=len(r.plans)<=8 and sum(_raw_plan_bytes(p)for p in r.plans)<=16<<20,'bounded raw geometry request')
        parts=tuple(_bounded_fingerprint(r.namespace,r.max_reads,p)for p in r.plans)
    elif t in (ContextualProgressiveObserverRequest,CompactContextualProgressiveObserverRequest):
        parts=_context_parts(r)
    elif t in (ReportedTrajectoryObserverRequest,CapturedTrajectoryObserverRequest,CompactCapturedTrajectoryObserverRequest):
        require(type(r.requests)is tuple and 1<=len(r.requests)<=64 and all(type(v)is ReportEndpointRequest and type(v.packet)is bytes for v in r.requests)and
            sum(len(v.packet)for v in r.requests)<=16<<20 and type(r.min_groups)is int and 2<=r.min_groups<=64 and r.max_reads<=(64 if t in (CapturedTrajectoryObserverRequest,CompactCapturedTrajectoryObserverRequest)else 192),
            'bounded raw trajectory request inventory')
        keys=_paths(r.paths,{v.context:v for v in r.requests})
        parts=(r.min_groups,_bounded_fingerprint(r.namespace,r.max_reads,r.paths),
            tuple(_bounded_fingerprint(r.namespace,r.max_reads,(v.context,v.packet,v.event,v.target_identity,v.labels))for v in r.requests))
        if t is CompactCapturedTrajectoryObserverRequest:
            parts+=((r.replay_mode,0 if r.shared_inventory is None else len(r.shared_inventory),
                'no_supplied_inventory'if r.shared_inventory is None else sha256(r.shared_inventory).hexdigest()),)
    else:
        cp=r.proof if type(r.proof)is CurrentSetProof else None
        p=r.proof if cp is None else cp.orientation
        require(type(p)is ContrastiveAtlasProof and type(p.specs)is tuple and len(p.specs)==2 and all(type(z)is RegionSpec for z in p.specs),
            'bounded typed observer model charts')
        require(type(p.fit)is tuple and type(p.select)is tuple and 1<=len(p.fit)+len(p.select)<=128,'bounded typed FIT/select inventory')
        require(type(p.regs)is tuple and 1<=len(p.regs)<=8 and type(p.maxiter)is int and 1<=p.maxiter<=256,'bounded typed model fit policy')
        residual=()if cp is None else cp.residual
        require(type(residual)is tuple and len(residual)<=63 and all(type(z)is FPEAnchorPair and type(z.group)is int and 0<=z.group<2**31 for z in (*p.fit,*p.select,*residual)),
            'bounded typed residual inventory')
        require(type(r.candidates)is tuple and 1<=len(r.candidates)<=256,'bounded typed held inventory')
        allrefs=(r.query,*r.candidates,*(v for pair in (*p.fit,*p.select,*residual)for v in (pair.left,pair.right)))
        require(all(type(z)is FacetRequest and type(z.packet)is bytes for z in allrefs)and
            sum(len(z.packet)for z in allrefs)+sum(len(k)for z in p.specs for k in z.packets)<=32<<20,'bounded raw directed/contrastive request')
        f=lambda z:_bounded_fingerprint(p.namespace,r.max_reads,z)
        if t in (ContrastiveObserverRequest,UnionContrastiveObserverRequest):
            policy=(r.query_group,)
        elif t in (DirectedCellObserverRequest,CalibratedIntervalObserverRequest):
            require(type(r.depths)is tuple and len(r.depths)==len(r.candidates) and all(type(z)is tuple and len(z)==len(p.specs[1].labels)for z in r.depths) and type(r.exact_anchors)is tuple and len(r.exact_anchors)<=len(r.candidates),'bounded typed directed cell policy')
            policy=(r.depths,r.exact_anchors)if t is DirectedCellObserverRequest else(r.query_group,r.depths,r.exact_anchors,r.source_engine,r.calibration_engine)
        elif t is CalibratedProgressiveObserverRequest:policy=(r.query_group,r.budget_bits,r.policy,r.round_width,r.max_depth,r.stop_when_converged)
        else:policy=(r.budget_bits,r.policy,r.round_width,r.max_depth,r.stop_when_certified)
        def pairtokens(v):return tuple((z.group,f(z.left),f(z.right))for z in v)
        parts=(f(p.binding_sha),tuple(f(z)for z in p.specs),f(p.mode),f(p.regs),p.maxiter,pairtokens(p.fit),pairtokens(p.select),
            None if cp is None else (f(cp.binding_sha),f(cp.calibration.mode),f(cp.calibration.risk),pairtokens(residual)),
            f(r.query),tuple(f(z)for z in r.candidates),f(policy))
    def qualified(v):
        if type(v)is tuple:return all(qualified(x)for x in v)
        return v is not None
    # Raw contrastive setup intentionally has no residual block; other
    # fingerprint slots cannot silently fall back to an ambiguous token.
    if t in (GeometryObserverRequest,PreparedGeometryObserverRequest,ReportedTrajectoryObserverRequest,CapturedTrajectoryObserverRequest,CompactCapturedTrajectoryObserverRequest,ContextualProgressiveObserverRequest,CompactContextualProgressiveObserverRequest):require(qualified(parts),'unencodable exact geometry/trajectory request')
    else:
        require(all(qualified(parts[i])for i in (0,1,2,3,4,5,6,8,9,10))and (parts[7]is None or qualified(parts[7])),
            'unencodable exact directed/contrastive request')
    return TypedObserverRequestCommitment(sha256(encode(dict(version='goa.typed-observer-request.v1',
        kind=kind,requested_engine=engine,wire_version=version,wire_sha=sha256(r.wire).hexdigest(),
        max_reads=r.max_reads,raw_request=parts))).hexdigest())

def _seal(kind,engine,version,commitment,status,matched,advisory,calls,bytes_,child,missing):
    return sha256(encode(dict(version='goa.typed-observer-dispatch.v1',kind=kind,requested_engine=engine,wire_version=version,
        request_commitment=commitment,status=status,canonical_reissue_matched=matched,advisory=advisory,actual_source_calls=calls,actual_source_bytes=bytes_,
        child_diagnostic=child,missing=missing))).hexdigest()

def inspect_typed_current_observer(body,*,request,commitment,receiver):
    require(type(body)is KnowledgeBody and type(receiver)is NKB2GeometryPort,'explicit external body and exact stock receiver required')
    kind,engine,version=_request_kind(request);r=request
    require(type(r.max_reads)is int and 1<=r.max_reads<=4096,'bounded typed current read cap')
    require(type(r.wire)is bytes and 1<=len(r.wire)<=8<<20,'bounded typed observer wire')
    require(type(commitment)is TypedObserverRequestCommitment,'explicit typed observer request commitment required')
    owner=body._owner;epoch=len(body._journal)
    # This untrusted header is only a negative filter; it cannot choose the
    # handler, authenticate or allow stock receiver metadata access.
    try:
        doc=decode(r.wire,8<<20);version_match=type(doc)is dict and doc.get('version')==version
    except (ValueError,TypeError,UnicodeError,RecursionError):version_match=False
    if not version_match:
        missing=('explicit_expected_advisory_wire_version',*_COMMON_MISSING);status='typed_advisory_version_refused'
        seal=_seal(kind,engine,version,None,status,False,None,0,0,None,missing)
        return TypedObserverInspection(kind,engine,version,None,status,False,None,None,0,0,None,None,None,missing,seal)
    if commit_typed_observer_request(r)!=commitment:
        missing=('exact_explicit_typed_request_commitment',*_COMMON_MISSING);status='typed_advisory_request_refused'
        seal=_seal(kind,engine,version,None,status,False,None,0,0,None,missing)
        return TypedObserverInspection(kind,engine,version,None,status,False,None,None,0,0,None,None,None,missing,seal)
    # No caller-supplied result, source receipt, receiver metadata or callback.
    # G94 lacks source bytes in legacy ObserverPreflight; issue once through
    # the exact existing producer and pass that result to the same finish seam
    # rather than parsing bytes from caller wire or re-reading HKB.
    t=type(r);reuse=None
    if t in (GeometryObserverRequest,PreparedGeometryObserverRequest):
        o,e=_observer_request(body,r.wire,receiver)
        if t is GeometryObserverRequest:
            current=issue_geometry_advisory(body,namespace=r.namespace,plans=r.plans,max_reads=r.max_reads)
        else:
            p=issue_prepared_geometry_advisory(body,namespace=r.namespace,plans=r.plans,prepared=r.prepared,max_reads=r.max_reads)
            current=p.advisory;reuse=p.reuse
        n=_finish_current_observer(body,r.wire,receiver,o,e,current);bytes_=current.batch.actual_source_bytes
    elif t is ContrastiveObserverRequest:
        n=inspect_current_contrastive_observer(body,proof=r.proof,query=r.query,candidates=r.candidates,wire=r.wire,
            receiver=receiver,query_group=r.query_group,max_reads=r.max_reads);bytes_=n.external_source_bytes
    elif t is UnionContrastiveObserverRequest:
        n=inspect_union_current_contrastive_observer(body,proof=r.proof,query=r.query,candidates=r.candidates,wire=r.wire,
            receiver=receiver,query_group=r.query_group,max_reads=r.max_reads);bytes_=n.external_source_bytes
    elif t is DirectedCellObserverRequest:
        n=inspect_current_directed_cell_observer(body,proof=r.proof,query=r.query,candidates=r.candidates,depths=r.depths,wire=r.wire,
            receiver=receiver,engine=r.engine,exact_anchors=r.exact_anchors,max_reads=r.max_reads);bytes_=n.external_source_bytes
    elif t is ProgressiveObserverRequest:
        n=inspect_current_progressive_observer(body,proof=r.proof,query=r.query,candidates=r.candidates,budget_bits=r.budget_bits,
            wire=r.wire,receiver=receiver,policy=r.policy,engine=r.engine,round_width=r.round_width,max_depth=r.max_depth,
            stop_when_certified=r.stop_when_certified,max_reads=r.max_reads);bytes_=n.external_source_bytes
    elif t is CalibratedIntervalObserverRequest:
        n=inspect_current_calibrated_interval_observer(body,proof=r.proof,query=r.query,candidates=r.candidates,query_group=r.query_group,
            depths=r.depths,wire=r.wire,receiver=receiver,engine=r.engine,source_engine=r.source_engine,calibration_engine=r.calibration_engine,
            exact_anchors=r.exact_anchors,max_reads=r.max_reads);bytes_=n.external_source_bytes
    elif t is CalibratedProgressiveObserverRequest:
        n=inspect_current_calibrated_progressive_observer(body,proof=r.proof,query=r.query,candidates=r.candidates,query_group=r.query_group,
            budget_bits=r.budget_bits,wire=r.wire,receiver=receiver,policy=r.policy,round_width=r.round_width,max_depth=r.max_depth,
            stop_when_converged=r.stop_when_converged,max_reads=r.max_reads);bytes_=n.external_source_bytes
    elif t is CompactContextualProgressiveObserverRequest:
        n=inspect_current_compact_contextual_progressive_observer(body,contexts=r.contexts,wire=r.wire,receiver=receiver,engine=r.engine,max_reads=r.max_reads,verification_mode=r.verification_mode);bytes_=n.external_source_bytes
    elif t is ContextualProgressiveObserverRequest:
        n=inspect_current_contextual_progressive_observer(body,contexts=r.contexts,wire=r.wire,receiver=receiver,engine=r.engine,max_reads=r.max_reads);bytes_=n.external_source_bytes
    elif t is ReportedTrajectoryObserverRequest:
        n=inspect_current_reported_trajectory_observer(body,namespace=r.namespace,requests=r.requests,paths=r.paths,wire=r.wire,receiver=receiver,
            min_groups=r.min_groups,mode=r.mode,max_reads=r.max_reads);bytes_=n.external_source_bytes
    elif t is CapturedTrajectoryObserverRequest:
        n=inspect_current_captured_trajectory_observer(body,namespace=r.namespace,requests=r.requests,paths=r.paths,wire=r.wire,receiver=receiver,
            min_groups=r.min_groups,mode=r.mode,max_reads=r.max_reads);bytes_=n.external_source_bytes
    else:
        n=inspect_current_compact_trajectory_observer(body,namespace=r.namespace,requests=r.requests,paths=r.paths,wire=r.wire,receiver=receiver,
            replay_mode=r.replay_mode,shared_inventory=r.shared_inventory,min_groups=r.min_groups,mode=r.mode,max_reads=r.max_reads);bytes_=n.external_source_bytes
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during typed observer dispatch')
    require(type(n)in (ObserverPreflight,ContrastiveObserverPreflight,DirectedCellObserverPreflight,ProgressiveObserverPreflight,CalibratedIntervalObserverPreflight,ReportedTrajectoryObserverPreflight,CapturedReportedTrajectoryObserverPreflight,CompactTrajectoryObserverPreflight,ContextualProgressiveObserverPreflight,CompactContextualProgressiveObserverPreflight),
        'unexpected observer result type')
    require(not n.source_authenticated and not n.source_association_verified and not n.actual_native_admission and not n.old_skill_current_positive and
        not n.execution_permitted and n.native_role_lease is None and not getattr(n,'factual_match_verified',False) and
        n.physical_ticks_added==n.readout_changes==0,'unexpected observer authority')
    require(type(n.external_source_calls)is int and n.external_source_calls>=0 and type(bytes_)is int and bytes_>=0,'invalid actual source accounting')
    matched=n.advisory_sha is not None
    require(matched or n.native is None,'unmatched wire exposed stock metadata')
    require(n.native is None or(type(n.native)is IncomingReceiver and not n.native.source_association_verified and n.native.physical_clock_incarnation is None),
        'unexpected native metadata authority')
    missing=n.missing
    seal=_seal(kind,engine,version,commitment.digest,n.status,matched,n.advisory_sha,n.external_source_calls,bytes_,n.diagnostic_binding_sha,missing)
    return TypedObserverInspection(kind,engine,version,commitment.digest,n.status,matched,n.external_status,n.advisory_sha,n.external_source_calls,bytes_,
        n.native,n,reuse,missing,seal)
