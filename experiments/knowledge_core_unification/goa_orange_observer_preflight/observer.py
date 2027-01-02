"""G94 ↔ actual incoming native role receiver preflight, readout-neutral.

The caller already owns an optional stock observe scope. This module does
not open it, construct a Window, choose a role, create an activation, deliver
an afferent, issue a tick or touch learning/decoder/ASAP. It observes two
independent interfaces, never turns metadata equality into source authority.
"""
from dataclasses import dataclass,field,asdict
from hashlib import sha256
from collections import Counter
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from ..goa_orange_integration.geometry_advisory import issue_geometry_advisory
from ..goa_orange_native.role_bridge import _role_pins
from ..goa_orange_native_temporal_provenance.envelope import split_event
from ziwago.memory import native_knowledge_port as port,native_role_resonance as rr
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Activation,ROLES,digest
from ziwago.memory.native_knowledge_coordinates import CoordinateLease
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
import numpy as np


def require(ok,message):
    if not ok:raise ValueError(message)


def _seal(x):return sha256(encode(x)).hexdigest()


def _sha(x):return type(x)is str and len(x)==64 and not set(x)-set('0123456789abcdef')


@dataclass(frozen=True)
class DeclaredExternalQuery:
    chart:str
    query_sha:str
    scope:str
    context:str
    knowledge_time:int
    predicate:str
    from_role:str
    to_role:str
    input_identity:str
    expected_anchor:str
    expected_identity:str
    external_cue64_sha:str
    cue_kind:str='external_hkb64_not_native_c'


@dataclass(frozen=True)
class ExternalSourceProof:
    block:str|None
    query_sha:str|None
    frame_sha:str
    status:str
    pins:tuple
    role:tuple


@dataclass(frozen=True)
class NativeRoleObservation:
    role:str
    page_key:str
    page_revision:int
    page_sha:str
    field_sha:str
    lane_sha:str
    zone:int
    page_revision_event_key:str
    page_event_tick_label:int
    page_event_source_sha:str
    page_event_kind:str='stored_revision_label_not_physical_role_origin'


@dataclass(frozen=True)
class IncomingZAP:
    source:str
    revision:int
    features_sha:str
    budget:int
    active_zones:tuple
    weights:tuple
    energy:tuple
    plan_pin:str
    role_order:tuple
    deferred_roles:tuple
    window_position:int
    window_start_label:int
    ca3_sha:str
    physical_delivery_performed:bool=field(default=False,init=False)


@dataclass(frozen=True)
class IncomingReceiver:
    mode:str
    budget:int
    native_c_fingerprint:str
    native_role_widths:tuple
    page_width:int
    native_role_field_sha:tuple
    bank_fingerprint:str
    bank_revision:int
    native_context_epoch:int|None
    native_lease_lineage:str|None
    role_records:tuple
    zap:IncomingZAP|None
    physical_clock_incarnation:None=field(default=None,init=False)
    physical_resonance_tick:None=field(default=None,init=False)
    acquired_role_origin_verified:bool=field(default=False,init=False)
    source_association_verified:bool=field(default=False,init=False)


@dataclass(frozen=True)
class ObserverPreflight:
    status:str
    advisory_sha:str|None
    external_batch_binding:str|None
    external_status:str|None
    external_declared:tuple
    external_proofs:tuple
    external_source_calls:int
    native:IncomingReceiver|None
    missing:tuple
    diagnostic_binding_sha:str|None
    boundary:str='independent_current_metadata_only'
    old_skill_current_positive:bool=field(default=False,init=False)
    source_authenticated:bool=field(default=False,init=False)
    source_association_verified:bool=field(default=False,init=False)
    native_role_lease:None=field(default=None,init=False)
    actual_native_admission:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)
    physical_ticks_added:int=field(default=0,init=False)
    readout_changes:int=field(default=0,init=False)


_COMMON_MISSING=('B1_owner_issued_external_subject_to_native_c64_mapping',
                 'C1_original_selected_physical_acquisition_and_HKB_commit_receipt',
                 'C2_current_per_role_original_source_association',
                 'C3_external_owner_wide_clock_cut_and_restore_incarnation',
                 'E1_independently_current_distinct_old_skill_and_matched_nonzero_dose',
                 'current_source_Wave42_independent_262_file_qualification')


def _external(doc):
    declarations=tuple(DeclaredExternalQuery(q['chart'],q['query'],q['scope'],q['context'],q['time'],q['predicate'],
        q['from_role'],q['to_role'],q['identity'],q['expected_anchor'],q['expected_identity'],q['external_hkb_cue64_sha'])
        for q in doc['declared_queries'])
    proofs=tuple(ExternalSourceProof(p['block'],p['query_sha'],p['frame'],p['status'],tuple(tuple(v)for v in p['pins']),tuple(p['role']))
        for p in doc['source_proofs'])
    require(all(q['cue_kind']=='external_hkb64_not_native_c'for q in doc['declared_queries']), 'external cue kind changed')
    require(doc['execution_permitted'] is False and doc['source_authenticated'] is False and
        all(doc['native'][k] is None for k in ('native_c_fingerprint','native_zap_pin','native_role_lease','physical_resonance_tick')) and
        doc['native']['source_association_verified'] is False and doc['native']['old_skill_current_positive'] is False,'unexpected advisory authority')
    return declarations,proofs


def _session_guard(adapter,s,binding):
    require(type(adapter)is NKB2GeometryPort and type(adapter.bank)is NativeKnowledgeCore,'exact existing receiver required')
    require(type(s)is port.Session and port._SESSION.get() is s and not s._closed,'live stock session required')
    require(s.owner is adapter.owner and s.core is adapter.bank,'foreign native session owner or bank')
    with port._LOCK:
        require(id(s.owner)in port._OWNERS and id(s.core)in port._CORES,'stock session not registered')
    adapter.view._guard(adapter.owner,adapter.bank)
    require(s.core_revision==s.core.revision and s.core_before==s.core.fingerprint(),'stale native session bank')
    require(binding is rr._BIND.get() and (binding is None or type(binding)is tuple and len(binding)==7 and binding[0]is s),'foreign role receiver binding')
    h=s.source
    require(type(h)is HarmonicCode and h.layout==s.core.layout and sum(h.layout.roles)==64,'stock native C64 contract changed')
    return h


def _records(adapter,lease,h):
    require(len(adapter.bank.pages)<=4096,"bounded native page census")
    pins=_role_pins(adapter,lease,h);pages={p.key:p for p in adapter.bank.pages}
    # Reuse N25 event-key parsing, treating stored labels strictly as data.
    seen=set();labels={}
    for p in pages.values():
        tick,zone,source=split_event(p.event)
        require(zone==p.zone and source==p.code.fingerprint and tick<=adapter.bank._last_event_tick[zone] and (zone,tick)not in seen,
                'inconsistent stored native Page.event label')
        seen.add((zone,tick));labels[p.key]=(tick,source)
    return tuple(NativeRoleObservation(p.role,p.key,p.page_revision,p.page_sha,p.field_sha,p.lane_sha,p.zone,p.event,labels[p.key][0],labels[p.key][1])for p in pins)


def _existing_zap(adapter,s,binding,lease,w):
    require(type(w)is rr.RoleWindow and w.session is s and w.binding is binding and w.cortex is adapter.owner.moe_cortex and port._WINDOW.get() is w,
            'foreign native current window')
    require(not w.delivered and not w.frame_rows and not w.local_rows and w.calls==0,'native window already advanced or not readout-neutral')
    require(type(w.start)is int and w.start>=0 and type(w.position)is int and w.position>=0 and _sha(w.ca3),'invalid native window labels')
    a=w.plan
    require(type(a)is Activation and a.issuer is adapter.bank._issuer and a.revision==adapter.bank.revision and a.source==s.source.fingerprint and
        a.budget==s.budget and type(a.features)is np.ndarray and a.features.dtype==np.dtype("<f4") and
        a.features.shape==(adapter.bank.zones,70)and np.isfinite(a.features).all(),'stale or foreign incoming ZAP plan')
    require(np.ascontiguousarray(a.features[:,:64]).tobytes()==np.ascontiguousarray(np.broadcast_to(np.concatenate(s.source.fields),(adapter.bank.zones,64))).tobytes(),
            "incoming ZAP feature bytes differ from native C64")
    require(not a.features.flags.writeable,"incoming ZAP features must retain stock frozen bytes")
    # Validate stock lease/activation and route metadata, do NOT create
    # activation, select roles or run the stock scheduling/ASAP operators.
    p=adapter.plan(lease,a)
    expected=tuple((r.address.key,r.address.role,r.zone,digest(r.lane.values))for r in p.routes)
    actual=tuple((r['record'],r['role'],r['zone'],r['geometry'])for r in w.readout)
    require(actual==expected and tuple((r['record'],r['role'])for r in w.deferred)==tuple((a.key,a.role)for a in p.deferred) and
            tuple(w.active_pairs)==p.interaction_indices,'incoming native role plan mismatch')
    actual_order=tuple((z,l.record,l.kind,l.index,digest(l.values),float(l.weight))for z,group in w.by_zone.items()for l in group)
    expected_lanes=tuple((r.zone,r.lane.record,r.lane.kind,r.lane.index,digest(r.lane.values),float(r.lane.weight))for r in p.routes)
    require(tuple(w.by_zone)==a.zones and Counter(actual_order)==Counter(expected_lanes),'incoming native role lanes differ from current stock plan')
    require(w.plan is a and port._WINDOW.get()is w,"incoming ZAP changed during preflight")
    plan_pin=_seal(dict(source=a.source,revision=a.revision,features=digest(a.features),budget=a.budget,zones=a.zones,weights=a.weights,energy=a.energy))
    return IncomingZAP(a.source,a.revision,digest(a.features),a.budget,a.zones,a.weights,a.energy,plan_pin,actual_order,tuple(a.role for a in p.deferred),w.position,w.start,w.ca3)


def _receiver(adapter):
    s=port._SESSION.get();binding=rr._BIND.get();w=port._WINDOW.get()
    if s is None:return 'no_current_native_receiver',None,('live_current_native_session',)
    h=_session_guard(adapter,s,binding);before=adapter.bank.fingerprint();records=();epoch=lineage=None;zap=None
    missing=[];status='native_observe_metadata_only'
    if s.mode!='observe':missing.append('native_receiver_not_observe_only');status='native_mode_refused'
    if binding is None or binding[1]is None:
        missing.append('actual_acquired_role_lease');status='source_only_or_unaddressed_observer' if s.mode=='observe' else status
    else:
        _,view,lease,_,sham,_,activation_source=binding
        require(view is adapter.view and type(lease)is CoordinateLease and sham is None and activation_source is None,'foreign current acquired role binding')
        current=adapter.validate(lease)
        require(current.fingerprint==h.fingerprint and all(np.array_equal(a,b)for a,b in zip(current.fields,h.fields,strict=True)), 'native C64 differs from actual lease')
        records=_records(adapter,lease,current);epoch=lease.context_epoch;lineage=lease.lineage
        if w is not None and s.mode=='observe':zap=_existing_zap(adapter,s,binding,lease,w)
        adapter.validate(lease)
    if zap is None:missing.append('actual_incoming_role_window_ZAP')
    if not records:missing.append('current_native_role_page_records')
    if s.ambiguous or s.events or s.windows:missing.append('previous_session_physical_history_not_preflight');status='native_session_not_pristine'
    # Capture only detached identity metadata; no Session, lease, carrier
    # vector, activation or clock label is exported as authority.
    out=IncomingReceiver(s.mode,s.budget,h.fingerprint,tuple(h.layout.roles),h.layout.width,
                        tuple((r,digest(v))for r,v in zip(ROLES,h.fields,strict=True)),before,adapter.bank.revision,epoch,lineage,records,zap)
    require(_session_guard(adapter,s,binding)is h,"native C object changed during preflight")
    require(adapter.bank.fingerprint()==before and port._WINDOW.get()is w,'native receiver changed during preflight')
    if binding is not None and binding[1]is not None:adapter.validate(binding[2])
    return status,out,tuple(missing)


def _observer_request(body,wire,receiver):
    require(type(body)is KnowledgeBody and type(receiver)is NKB2GeometryPort,'explicit external body and exact stock receiver required')
    owner=body._owner;epoch=len(body._journal)
    require(type(wire)is bytes and 1<=len(wire)<=8<<20,"bounded G94 advisory wire")
    return owner,epoch


def _finish_current_observer(body,wire,receiver,owner,epoch,current):
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during advisory reissue')
    if current.wire!=wire:return ObserverPreflight('external_advisory_stale_or_altered',None,None,None,(),(),current.batch.actual_calls,None,('exact_current_G94_advisory',*_COMMON_MISSING),None)
    doc=decode(current.wire,8<<20);declarations,proofs=_external(doc);adv=sha256(current.wire).hexdigest()
    ext_status=doc['status'];binding=doc['batch_binding'];calls=doc['actual_source_calls']
    if ext_status!='current_explicit_batch':
        return ObserverPreflight('external_scope_refused',adv,binding,ext_status,declarations,proofs,calls,None,('qualified_external_scope',*_COMMON_MISSING),None)
    try:status,native,missing=_receiver(receiver)
    except (ValueError,RuntimeError,TypeError,KeyError,IndexError,AttributeError) as e:
        # Stock validation failures do not expose partially observed pins.
        status='native_receiver_refused';native=None;missing=(str(e),)
    require(body._owner is owner and len(body._journal)==epoch,'external source changed during receiver preflight')
    # Detached diagnostic binding, not a join/lease/clock or semantic proof.
    seal=_seal(dict(version='goa.native-observer-preflight.v1',advisory=adv,status=status,external=binding,
                    native=None if native is None else asdict(native),
                    missing=missing+_COMMON_MISSING))
    return ObserverPreflight(status,adv,binding,ext_status,declarations,proofs,calls,native,missing+_COMMON_MISSING,seal)


def inspect_current_observer(body,*,namespace,plans,wire,receiver,max_reads=4096):
    """Strict dual-interface diagnostic; never opens or changes either owner.

    Caller serializes an already active stock receiver and external source.
    G94 exact reissue uses only actual HKB queries from the explicit plans.
    Native metadata comes only from the actual registered ContextVars and
    live bank/view (no caller-supplied native receipt or session object).
    """
    owner,epoch=_observer_request(body,wire,receiver)
    # G94 verification is exactly current reissue + canonical byte comparison.
    # Keep the actual reissue accounting even if caller wire is stale.
    current=issue_geometry_advisory(body,namespace=namespace,plans=plans,max_reads=max_reads)
    return _finish_current_observer(body,wire,receiver,owner,epoch,current)
