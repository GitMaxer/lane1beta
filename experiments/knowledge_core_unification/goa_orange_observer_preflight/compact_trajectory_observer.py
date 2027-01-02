"""Explicit conditional compact trajectory replay, existing N57 finish seam."""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode
from ..goa_orange_integration.compact_captured_trajectory_advisory import (pack_captured_trajectory_transport,
    unpack_captured_trajectory_transport,VERSION,MAX_WIRE)
from ..goa_orange_integration.reported_trajectory_advisory import issue_captured_reported_trajectory_advisory
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from .observer import _COMMON_MISSING,IncomingReceiver,require
from .reported_trajectory_observer import CapturedReportedTrajectoryObserverPreflight,_finish_current_trajectory_observer

@dataclass(frozen=True)
class CompactTrajectoryObserverPreflight:
    status:str
    advisory_sha:str|None
    external_status:str|None
    full_advisory_sha:str|None
    inventory_sha:str|None
    replay_mode:str
    compact_wire_bytes:int
    supplied_inventory_bytes:int
    required_inventory_bytes:int
    full_wire_bytes:int
    paid_input_bytes:int
    external_source_calls:int
    external_source_bytes:int
    native:IncomingReceiver|None
    inspection:CapturedReportedTrajectoryObserverPreflight|None
    missing:tuple
    diagnostic_binding_sha:str
    boundary:str='conditional_compact_current_source_replay_and_native_metadata_only'
    conditional_replay_only:bool=field(default=True,init=False)
    standalone_receipt:bool=field(default=False,init=False)
    independent_source_reread:bool=field(default=False,init=False)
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

_MISSING=(*_COMMON_MISSING,'conditional_compact_replay_is_not_standalone_source_or_native_authority')
def _sha(w):return sha256(w).hexdigest()

def inspect_current_compact_trajectory_observer(body,*,namespace,requests,paths,wire,receiver,replay_mode,shared_inventory=None,min_groups=2,mode='integer_cached',max_reads=64):
    require(type(body)is KnowledgeBody and type(receiver)is NKB2GeometryPort,'explicit external HKB and exact stock receiver')
    require(type(wire)is bytes and 1<=len(wire)<=MAX_WIRE,'bounded compact trajectory wire')
    require(type(replay_mode)is str and replay_mode in ('supplied_inventory','local_replay')and
        (shared_inventory is not None)==(replay_mode=='supplied_inventory'),'explicit compact replay mode and shared inventory input')
    if shared_inventory is not None:require(type(shared_inventory)is bytes and 1<=len(shared_inventory)<=MAX_WIRE,'bounded paid shared Frame input')
    paid=0 if shared_inventory is None else len(shared_inventory);owner=body._owner;epoch=len(body._journal)
    def guard():require(body._owner is owner and len(body._journal)==epoch,'external source changed during compact trajectory replay')
    def refuse(status,missing,calls=0,bytes_=0):
        seal=_sha(encode(dict(version='goa.compact-trajectory-observer.v1',status=status,replay_mode=replay_mode,
            supplied_inventory_bytes=paid,compact_wire_bytes=len(wire),actual_source_calls=calls,actual_source_bytes=bytes_,missing=missing)))
        return CompactTrajectoryObserverPreflight(status,None,None,None,None,replay_mode,len(wire),paid,0,0,len(wire)+paid,
            calls,bytes_,None,None,missing,seal)
    # Supplied inventory is explicit paid data, never trusted simply because
    # a digest matches. Verify exact canonical reconstruction before reading
    # HKB, then compare against a newly actual captured source inventory.
    full=None
    if shared_inventory is not None:
        try:full=unpack_captured_trajectory_transport(wire,shared_inventory)
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,RecursionError,UnicodeError)as e:
            return refuse('compact_trajectory_inventory_refused',(str(e),*_MISSING))
    guard()
    current=issue_captured_reported_trajectory_advisory(body,namespace=namespace,requests=requests,paths=paths,min_groups=min_groups,mode=mode,max_reads=max_reads)
    guard()
    packet=pack_captured_trajectory_transport(current.wire);guard()
    matches=packet.wire==wire and (shared_inventory is None or packet.inventory_wire==shared_inventory)
    if full is not None:matches=matches and full==current.wire
    if not matches:
        return refuse('compact_trajectory_stale_or_altered',('exact_current_compact_trajectory_and_frame_inventory',*_MISSING),
            current.actual_source_calls,current.actual_source_bytes)
    # Exactly one current source acquisition. Use the same reviewed N57
    # proof/arithmetic/metadata finish, no second captured reissue.
    child=_finish_current_trajectory_observer(body,namespace=namespace,requests=requests,paths=paths,wire=current.wire,receiver=receiver,
        min_groups=min_groups,mode=mode,max_reads=max_reads,captured=True,current=current,owner=owner,epoch=epoch)
    guard()
    require(child.advisory_sha==packet.full_wire_sha and child.source_acquisition=='single_captured_stock_read'and child.independent_source_reread is False,
        'unexpected compact replay child scope')
    missing=child.missing+('conditional_transport_requires_exact_current_frame_inventory',)
    adv=_sha(wire);seal=_sha(encode(dict(version='goa.compact-trajectory-observer.v1',advisory=adv,full_advisory=packet.full_wire_sha,
        inventory=packet.inventory_sha,replay_mode=replay_mode,supplied_inventory_bytes=paid,child=child.diagnostic_binding_sha,missing=missing)))
    return CompactTrajectoryObserverPreflight(child.status,adv,child.external_status,packet.full_wire_sha,packet.inventory_sha,
        replay_mode,len(wire),paid,len(packet.inventory_wire),packet.full_wire_bytes,len(wire)+paid,child.external_source_calls,
        child.external_source_bytes,child.native,child,missing,seal)
