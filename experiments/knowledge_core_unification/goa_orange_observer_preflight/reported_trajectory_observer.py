"""Opt-in current ordered reported metric trajectory and stock metadata."""
from dataclasses import dataclass,field,asdict
from hashlib import sha256
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode,decode
from ..goa_orange_integration.reported_trajectory_advisory import (issue_reported_trajectory_advisory,verify_trajectory_document,VERSION,
    issue_captured_reported_trajectory_advisory,verify_captured_trajectory_document,CAPTURED_VERSION)
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from .observer import _receiver,_COMMON_MISSING,IncomingReceiver,require

@dataclass(frozen=True)
class ReportedTrajectoryObserverPreflight:
    status:str
    advisory_sha:str|None
    external_status:str|None
    ordered_paths:tuple
    declared_endpoints:tuple
    endpoint_reports:tuple
    trajectories:tuple
    batch_counts:tuple
    independent_endpoint_counts:tuple
    refused_frame_counts:tuple
    external_source_calls:int
    external_source_bytes:int
    native:IncomingReceiver|None
    missing:tuple
    diagnostic_binding_sha:str|None
    boundary:str='independent_current_reported_metric_trajectory_and_native_metadata_only'
    source_authenticated:bool=field(default=False,init=False)
    source_association_verified:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    factual_composition_verified:bool=field(default=False,init=False)
    target_candidate_authorized:bool=field(default=False,init=False)
    old_skill_current_positive:bool=field(default=False,init=False)
    native_role_lease:None=field(default=None,init=False)
    actual_native_admission:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)
    physical_ticks_added:int=field(default=0,init=False)
    readout_changes:int=field(default=0,init=False)

@dataclass(frozen=True)
class CapturedReportedTrajectoryObserverPreflight(ReportedTrajectoryObserverPreflight):
    boundary:str='single_current_source_capture_independent_metric_audit_and_native_metadata_only'
    captured_endpoint_counts:tuple=()
    source_acquisition:str='single_captured_stock_read'
    independent_source_reread:bool=field(default=False,init=False)

_MISSING=(*_COMMON_MISSING,'same_group_reported_displacement_is_not_factual_composition_or_native_source')

def _freeze(x):
    # Canonical immutable detached diagnostic, not a live receipt object.
    if type(x)is dict:return tuple((k,_freeze(v))for k,v in sorted(x.items()))
    if type(x)is list:return tuple(_freeze(v)for v in x)
    return x

def inspect_current_reported_trajectory_observer(body,*,namespace,requests,paths,wire,receiver,min_groups=2,mode='integer_cached',max_reads=192):
    return _inspect(body,namespace=namespace,requests=requests,paths=paths,wire=wire,receiver=receiver,min_groups=min_groups,mode=mode,max_reads=max_reads,captured=False)

def inspect_current_captured_trajectory_observer(body,*,namespace,requests,paths,wire,receiver,min_groups=2,mode='integer_cached',max_reads=64):
    """Opt-in one actual source acquisition, independent receipt/arithmetic audit."""
    return _inspect(body,namespace=namespace,requests=requests,paths=paths,wire=wire,receiver=receiver,min_groups=min_groups,mode=mode,max_reads=max_reads,captured=True)

def _inspect(body,*,namespace,requests,paths,wire,receiver,min_groups,mode,max_reads,captured):
    require(type(body)is KnowledgeBody and type(receiver)is NKB2GeometryPort,'explicit external HKB and exact stock receiver')
    require(type(wire)is bytes and 1<=len(wire)<=8<<20,'bounded trajectory advisory wire')
    owner=body._owner;epoch=len(body._journal)
    issuer=issue_captured_reported_trajectory_advisory if captured else issue_reported_trajectory_advisory
    current=issuer(body,namespace=namespace,requests=requests,paths=paths,min_groups=min_groups,mode=mode,max_reads=max_reads)
    return _finish_current_trajectory_observer(body,namespace=namespace,requests=requests,paths=paths,wire=wire,receiver=receiver,
        min_groups=min_groups,mode=mode,max_reads=max_reads,captured=captured,current=current,owner=owner,epoch=epoch)

def _finish_current_trajectory_observer(body,*,namespace,requests,paths,wire,receiver,min_groups,mode,max_reads,captured,current,owner,epoch):
    typ=CapturedReportedTrajectoryObserverPreflight if captured else ReportedTrajectoryObserverPreflight
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during reported trajectory reissue')
    calls=current.actual_source_calls;bytes_=current.actual_source_bytes
    require(type(calls)is int and calls>=0 and type(bytes_)is int and bytes_>=0,'invalid actual trajectory source accounting')
    if current.wire!=wire:
        return typ('trajectory_advisory_stale_or_altered',None,None,(),(),(),(),(),(),(),calls,bytes_,None,('exact_current_reported_trajectory_advisory',*_MISSING),None)
    doc=decode(current.wire,8<<20);expected_native=dict(status='not_admitted_cross_source_native_boundary',native_c_fingerprint=None,native_zap_pin=None,
        native_role_lease=None,physical_resonance_tick=None,source_association_verified=False,old_skill_current_positive=False)
    require(doc['native']==expected_native,'unexpected trajectory native authority')
    validator=verify_captured_trajectory_document if captured else verify_trajectory_document
    complete=validator(doc,namespace,requests,paths,min_groups,mode,max_reads)
    t=doc['total_counts'];require(calls==t['hkb_calls']and bytes_==t['frame_bytes']+t['raw_source_bytes'],'trajectory reported source accounting differs')
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during trajectory proof validation')
    native=None
    if doc['status']!='reported_trajectory_batch_only'or not complete:
        status='trajectory_scope_partial'if doc['status']=='reported_trajectory_batch_only'else'trajectory_scope_refused'
        missing=('complete_current_common_group_trajectory_inventory',)
    else:
        try:status,native,missing=_receiver(receiver)
        except (ValueError,RuntimeError,TypeError,KeyError,IndexError,AttributeError)as e:status='native_receiver_refused';missing=(str(e),)
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during trajectory stock observer preflight')
    missing+=_MISSING;adv=sha256(current.wire).hexdigest()
    seal=sha256(encode(dict(version='goa.captured-reported-trajectory-observer.v1'if captured else'goa.reported-trajectory-observer.v1',advisory=adv,status=status,
        native=None if native is None else asdict(native),missing=missing))).hexdigest()
    return typ(status,adv,doc['status'],_freeze(doc['paths']),_freeze(doc['declared_endpoints']),
        _freeze(doc['endpoints']),_freeze(doc['trajectories']),_freeze(doc['batch_counts']),_freeze(doc['independent_endpoint_counts']),
        _freeze(doc['refused_frame_counts']),calls,bytes_,native,missing,seal,**(dict(captured_endpoint_counts=_freeze(doc['captured_endpoint_counts']))if captured else {}))
