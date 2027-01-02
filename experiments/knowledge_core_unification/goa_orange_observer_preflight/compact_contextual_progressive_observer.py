"""Explicit compact N60 transport; independent live N59 reissue is mandatory."""
from dataclasses import dataclass,fields
from hashlib import sha256
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode
from ..goa_orange_integration.contextual_progressive_advisory import issue_contextual_progressive_advisory
from ..goa_orange_integration.compact_contextual_progressive_advisory import VERSION,_MAX_WIRE,_pack_issued,_unpack_with_paid_bytes
from ..goa_orange_integration.structured_contextual_progressive_advisory import _issue_structured_current,_compact_structured
from .contextual_progressive_observer import ContextualProgressiveObserverPreflight,_finish_contextual_current
from .observer import require
from .calibrated_interval_observer import _MISSING
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort

@dataclass(frozen=True)
class CompactContextualProgressiveObserverRequest:
    contexts:tuple
    wire:bytes
    engine:str='multi'
    max_reads:int=4096
    verification_mode:str='reissue_compact'

@dataclass(frozen=True)
class CompactContextualProgressiveObserverPreflight(ContextualProgressiveObserverPreflight):
    boundary:str='independent_current_compact_context_batch_numeric_set_and_stock_metadata_only'
    full_wire_sha:str|None=None
    full_wire_bytes:int=0
    paid_shared_table_bytes:int=0
    compact_wire_bytes:int=0
    verification_mode:str|None=None

def inspect_current_compact_contextual_progressive_observer(body,*,contexts,wire,receiver,engine='multi',max_reads=4096,verification_mode='reissue_compact'):
    require(type(body)is KnowledgeBody and type(receiver)is NKB2GeometryPort and type(wire)is bytes and 1<=len(wire)<=_MAX_WIRE,
        'explicit exact body and stock receiver and bounded compact contextual wire')
    require(type(verification_mode)is str and verification_mode in ('reissue_compact','expand_compare','structured_reissue','structured_expand_compare'),'explicit compact contextual verification mode')
    owner=body._owner;epoch=len(body._journal)
    reconstructed=None;paid_bytes=None
    if verification_mode in ('expand_compare','structured_expand_compare'):
        try:
            reconstructed,paid_bytes=_unpack_with_paid_bytes(wire)
        except (ValueError,TypeError,UnicodeError,RecursionError):
            return CompactContextualProgressiveObserverPreflight('compact_contextual_transport_refused',None,None,(),0,0,0,0,None,0,0,None,
                ('canonical_compact_contextual_transport',*_MISSING),None,verification_mode=verification_mode)
    # Strict fresh source acquisition. In compact-reissue mode never expand
    # caller tables. In expand-compare mode the canonical standalone inverse
    # serves ONLY as comparison bytes; metadata always uses the independently
    # issued actual current full source document, never caller reconstruction.
    if verification_mode in ('structured_reissue','structured_expand_compare'):
        actual=_issue_structured_current(body,contexts=contexts,engine=engine,max_reads=max_reads,expected_full=reconstructed)
        doc=actual.doc;full_sha=actual.full_sha;full_bytes=actual.full_bytes
        if verification_mode=='structured_reissue':
            compact=_compact_structured(actual,body);matched=compact.wire==wire
            shared_bytes=compact.shared_table_bytes
        else:
            # Exact streamed byte comparison with the canonical standalone
            # reconstruction, not just digest equality. No full current JSON
            # buffer or current compact re-pack is needed.
            matched=actual.matched_full;shared_bytes=paid_bytes
    else:
        full=issue_contextual_progressive_advisory(body,contexts=contexts,engine=engine,max_reads=max_reads)
        if verification_mode=='reissue_compact':
            compact,doc=_pack_issued(full);matched=compact.wire==wire
            full_sha=compact.full_wire_sha;full_bytes=compact.full_wire_bytes;shared_bytes=compact.shared_table_bytes
        else:
            doc=decode(full.wire,_MAX_WIRE);matched=reconstructed==full.wire
            full_sha=sha256(full.wire).hexdigest();full_bytes=len(full.wire);shared_bytes=paid_bytes
    require(body._owner is owner and len(body._journal)==epoch,'source changed during compact contextual reissue')
    if not matched:
        return CompactContextualProgressiveObserverPreflight('compact_contextual_advisory_stale_or_altered',None,None,(),
            doc['actual_source_calls'],doc['actual_source_bytes'],0,0,None,0,0,None,('exact_current_compact_contextual_advisory',*_MISSING),None,
            verification_mode=verification_mode)
    current=_finish_contextual_current(body,doc,contexts,engine,max_reads,receiver,owner,epoch,sha256(wire).hexdigest(),
        seal_version='goa.compact-contextual-progressive-observer.v1:'+verification_mode)
    kwargs={f.name:getattr(current,f.name)for f in fields(ContextualProgressiveObserverPreflight)if f.init and f.name!='boundary'}
    return CompactContextualProgressiveObserverPreflight(**kwargs,full_wire_sha=full_sha,
        full_wire_bytes=full_bytes,paid_shared_table_bytes=shared_bytes,compact_wire_bytes=len(wire),verification_mode=verification_mode)
