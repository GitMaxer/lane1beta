"""Role-addressed continuation of one genuine native RACR Window.

Opt-in research adapter. Existing RACR owns the lease, ZAP activation and
actual afferent; Blue owns only the physical-prefix observer and remaining
lane *order*. No new HKB/GOA, teacher, clock, activation or lane geometry.
"""
from __future__ import annotations
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import json
from math import isfinite
from typing import Any
from ziwago.memory import native_knowledge_port as port
from ziwago.memory.native_knowledge_core import digest, HarmonicCode
from ziwago.memory.native_knowledge_coordinates import CoordinateView, CoordinateLease, plan_role_read
from ziwago.memory.native_role_resonance import RoleWindow, PhaseGOA, role_session

try:
    from .physical_window_extension import Bits, PrefixReceipt, bits, observe_window, ordered_remaining
except ImportError:
    from physical_window_extension import Bits, PrefixReceipt, bits, observe_window, ordered_remaining

ROLE_MODES=('observe','unread_first','repeat_prefix','reverse_order','phase_unread')
MAX_DIAGNOSTIC_BYTES=65536


@dataclass(frozen=True)
class AddressPin:
    role:str
    record:str
    page_revision:int
    page_sha:str
    event:str
    field_sha:str

    @classmethod
    def from_role_address(cls, a):
        return cls(a.role,a.key,a.revision,a.page_sha,a.event,a.field_sha)


@dataclass(frozen=True)
class RoutePin:
    address:AddressPin
    zone:int
    tile:int
    geometry:Bits
    original_weight:float


@dataclass(frozen=True)
class RoleAdmission:
    input_source:str
    lease_source:str
    activation_source:str
    bank:str
    revision:int
    context_epoch:int
    lineage:str
    ca3:str
    start:int
    position:int
    budget:int
    active_zones:tuple[int,...]
    zone_weights:tuple[float,...]
    energy:tuple[float,...]
    routes:tuple[RoutePin,...]
    deferred:tuple[AddressPin,...]
    eligible_pairs:tuple[int,...]


@dataclass(frozen=True)
class RoleWaveReceipt:
    admission:RoleAdmission
    prefix:PrefixReceipt
    final:PrefixReceipt
    token_events:tuple[bool,...]
    prior_windows:int
    direct_first:int
    direct_second:int
    fallback_deliveries:int
    zero_dose:int
    planner_deferred:tuple[AddressPin,...]
    authorized_undelivered:tuple[AddressPin,...]
    delivered_roles:tuple[AddressPin,...]
    second_new_roles:tuple[AddressPin,...]
    second_dose:float
    prefix_diagnostic:bytes|None=None


def _route_key(z,l):
    return int(z),l.record,l.kind,l.index,bits(l.values).sha,float(l.weight)


def _delivery_key(d):
    return d.zone,d.record,d.kind,d.tile,d.geometry.sha,float(d.original_weight)


def _pin_key(p):
    return p.zone,p.address.record,p.address.role,p.tile,p.geometry.sha,p.original_weight


def _inventory_signature(inv):
    return tuple(sorted((_route_key(z,l),id(l)) for z,ls in inv.items() for l in ls))


def _activation_signature(a):
    return (a.source,a.revision,a.budget,a.zones,a.weights,a.energy,digest(a.features),id(a.issuer))


def _readout_signature(rows):
    # Explicit native RACR schema: no synthetic field/score reconstruction.
    keys=('record','role','zone','geometry')
    if any(set(r)!=set(keys) for r in rows):
        raise ValueError('unsupported role readout metadata')
    return tuple(tuple(r[k] for k in keys) for r in rows)


@dataclass(eq=False)
class _Fence:
    owner:Any
    win:RoleWindow
    session:Any
    plan:Any
    binding:tuple
    readout:Any
    readout_signature:tuple
    inventory_signature:tuple
    activation_signature:tuple
    max_gain:float
    prior_windows:int
    admission:RoleAdmission


class RoleProtocol:
    """Cooperative exact-owner fence for one immutable, already-open lease.

    Deliberately refuses a different input/candidate h. Future mixed-query
    candidate activation would need explicit separately authorized lease+ZAP,
    not silent reuse of the first activation. Ordinary mixed *lease* is
    supported from presentation start because Session.source equals lease.h.
    """

    def __init__(self,owner,bank,view,lease,input_source,*,phase=None,prefix_observer=None):
        if not isinstance(view,CoordinateView) or not isinstance(lease,CoordinateLease) or not isinstance(input_source,HarmonicCode):
            raise TypeError('exact role coordinate scope required')
        h=view.validate(lease,owner=owner,bank=bank)
        if input_source.layout!=h.layout or input_source.fingerprint!=h.fingerprint:
            raise ValueError('input source differs from immutable lease; fresh session/activation required')
        if phase is not None and not isinstance(phase,PhaseGOA):
            raise TypeError('phase must be frozen FIT-only PhaseGOA')
        self.owner=owner;self.bank=bank;self.view=view;self.lease=lease;self.source=h.fingerprint
        if prefix_observer is not None and not callable(prefix_observer):raise TypeError('prefix_observer must be pure callback')
        self.phase=phase;self.records=[];self._fence=None
        self.prefix_observer=prefix_observer;self._observed=False;self._diagnostic=None

    def admit(self,owner,win):
        if owner is not self.owner or not isinstance(win,RoleWindow) or port._WINDOW.get() is not win:
            raise ValueError('foreign/non-RACR live Window')
        s=win.session
        b=win.binding
        if (len(b)!=7 or b[0] is not s or b[1] is not self.view or b[2] is not self.lease
                or b[3] is not None or b[4] is not None or b[6] is not None
                or s.owner is not owner or s.core is not self.bank or s.mode!='CB'):
            raise ValueError('not the original acquired-page role binding')
        h=self.view.validate(self.lease,owner=owner,bank=self.bank)
        a=win.plan
        if s.source.fingerprint!=self.source or a.source!=self.source or h.fingerprint!=self.source:
            raise ValueError('input/lease/activation identity mismatch')
        if a.budget!=s.budget or a.revision!=s.core_revision:
            raise ValueError('changed original ZAP budget or revision')
        p=plan_role_read(self.view,self.lease,a)
        if (p.lineage!=self.lease.lineage or p.bank_revision!=self.lease.bank_revision
                or p.context_epoch!=self.lease.context_epoch or p.operator_calls!=0 or win.calls!=0):
            raise ValueError('role planning identity or operator mismatch')
        pins=tuple(RoutePin(AddressPin.from_role_address(r.address),r.zone,r.lane.index,bits(r.lane.values),float(r.lane.weight)) for r in p.routes)
        deferred=tuple(AddressPin.from_role_address(r) for r in p.deferred)
        planned={_pin_key(r) for r in pins}
        observed={_route_key(z,l) for z,ls in win.by_zone.items() for l in ls}
        if planned!=observed or len(planned)!=sum(map(len,win.by_zone.values())) or set(win.by_zone)!=set(a.zones):
            raise ValueError('role lane membership/weight differs from exact planner')
        expected=tuple((r.address.key,r.address.role,r.zone,digest(r.lane.values)) for r in p.routes)
        if (_readout_signature(win.readout)!=expected or
                win.deferred!=[dict(record=a.key,role=a.role) for a in p.deferred] or
                tuple(win.active_pairs)!=p.interaction_indices):
            raise ValueError('native RACR metadata differs from planner')
        admission=RoleAdmission(self.source,h.fingerprint,a.source,self.bank.fingerprint(),self.bank.revision,self.lease.context_epoch,
            self.lease.lineage,win.ca3,win.start,win.position,s.budget,tuple(a.zones),tuple(a.weights),tuple(a.energy),pins,deferred,p.interaction_indices)
        f=_Fence(owner,win,s,a,b,win.readout,_readout_signature(win.readout),_inventory_signature(win.by_zone),_activation_signature(a),
            s.max_gain,len(s.windows),admission)
        self._fence=f;self._observed=False;self._diagnostic=None
        self.guard(f,owner,win)
        return f

    def resonance_rows(self,f,win):
        # The old PrefixReceipt's Resonance is whole-page score/fields/
        # interactions. RACR has exact typed address routes instead. Keep
        # its generic tuple empty, record the actual route pins in admission.
        # Native RoleWindow.readout is neither changed nor hidden.
        self.guard(f,f.owner,win)
        return ()

    def guard(self,f,owner,win):
        if f is not self._fence or f.owner is not owner or f.win is not win or port._WINDOW.get() is not win or win.session is not f.session:
            raise ValueError('foreign/closed prefix boundary')
        s=f.session
        h=self.view.validate(self.lease,owner=owner,bank=self.bank)
        if (h.fingerprint!=self.source or win.binding is not f.binding or win.plan is not f.plan
                or s.source.fingerprint!=self.source or s.budget!=f.admission.budget or s.max_gain!=f.max_gain
                or self.bank.fingerprint()!=f.admission.bank or self.bank.revision!=f.admission.revision
                or len(s.windows)!=f.prior_windows or s.ambiguous
                or _activation_signature(win.plan)!=f.activation_signature
                or win.readout is not f.readout or _readout_signature(win.readout)!=f.readout_signature
                or _inventory_signature(win.by_zone)!=f.inventory_signature or set(win.by_zone)!=set(f.admission.active_zones)
                or win.ca3!=f.admission.ca3 or win.position!=f.admission.position or win.start!=f.admission.start):
            raise ValueError('changed lease, ZAP, source, role inventory or physical Window')
        if (win.deferred!=[dict(record=p.record,role=p.role) for p in f.admission.deferred]
                or tuple(win.active_pairs)!=f.admission.eligible_pairs or win.calls!=0):
            raise ValueError('changed deferred/interaction metadata')

    def schedule(self,f,inventory,prefix,mode,limit):
        self.guard(f,f.owner,f.win)
        if prefix.source!=self.source or prefix.ca3!=f.admission.ca3 or prefix.revision!=f.admission.revision or prefix.start!=f.admission.start:
            raise ValueError('foreign first physical prefix')
        # Optional trusted pure diagnostic only. Callback receives immutable
        # admission/prefix, never the live owner or mutable Window. Result is
        # serialized into bounded immutable JSON and is NEVER a schedule input.
        if self.prefix_observer is not None:
            if self._observed:raise RuntimeError('prefix observer already called')
            self._observed=True
            before=json.dumps(f.win.delivered,sort_keys=True,allow_nan=False)
            value=self.prefix_observer(f.admission,prefix)
            self.guard(f,f.owner,f.win)
            if json.dumps(f.win.delivered,sort_keys=True,allow_nan=False)!=before:
                raise RuntimeError('prefix observer changed native deliveries')
            data=json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
            if len(data)>MAX_DIAGNOSTIC_BYTES:raise ValueError('prefix diagnostic too large')
            self._diagnostic=data
        if mode=='observe':return inventory
        if mode=='reverse_order':return {z:tuple(reversed(ls)) for z,ls in inventory.items()}
        if mode=='repeat_prefix' or self.phase is None:
            return ordered_remaining(inventory,prefix,mode)
        if mode!='unread_first' or self.phase is None:
            raise ValueError('unsupported role schedule')
        # Optional frozen FIT phase model applied ONLY after the real first
        # wave: prioritize verified unseen roles before previously delivered
        # in their original authorized zone. No target, no phase re-fit.
        seen={_delivery_key(d) for d in prefix.deliveries if d.requested_dose>0}
        elapsed=prefix.boundary-prefix.start
        out={}
        for z,ls in inventory.items():
            if not ls or not any(_route_key(z,l) in seen for l in ls):
                out[z]=ls;continue
            offset=(elapsed+5*prefix.position+3*z)%len(ls)
            order=ls[offset:]+ls[:offset]
            unseen=tuple(l for l in order if _route_key(z,l) not in seen)
            known=tuple(l for l in order if _route_key(z,l) in seen)
            ranked=self.phase.order(prefix.position,unseen)+self.phase.order(prefix.position,known)
            out[z]=ranked[-offset:]+ranked[:-offset] if offset else ranked
        return out

    def record(self,f,prefix,final,onsets,prior):
        self.guard(f,f.owner,f.win)
        if prefix.resonances or final.resonances:
            raise ValueError('fabricated whole-page resonance metadata')
        if prefix.source!=self.source or final.source!=self.source or prefix.frames!=final.frames[:len(prefix.frames)]:
            raise ValueError('wrong paired physical prefix')
        authorized={_pin_key(p):p.address for p in f.admission.routes}
        delivered=[];first=[];second=[];zero=0;fallback=0
        for d in final.deliveries:
            k=_delivery_key(d)
            if k not in authorized or d.applied_weight!=d.original_weight:
                # A fallback is not a leased-page delivery. This strict
                # session does not allow any; fail closed rather than report
                # an unauthorized success. Positive fallback count in a
                # completed strict result is necessarily zero.
                if d.record in ('source','source_only') and d.requested_dose>0:fallback+=1
                raise ValueError('non-leased or changed-weight delivery; fallback='+str(fallback))
            if d.requested_dose>0:
                if d.base==d.afferent or d.measured_delta_norm<=0:
                    raise ValueError('positive dose without actual delta')
                a=authorized[k];delivered.append(a)
                (first if d.tick<=prefix.boundary else second).append(a)
            else:zero+=1
        if len(final.deliveries)!=len(f.win.delivered):
            raise ValueError('native/immutable ledger mismatch')
        for d,r in zip(final.deliveries,f.win.delivered,strict=True):
            if (d.tick,d.zone,d.record,d.kind,d.tile,d.requested_dose)!=(r['tick'],r['zone'],r['record'],r['kind'],r['tile'],r['dose']):
                raise ValueError('native/immutable receipt disagreement')
        unique=lambda rows:tuple(dict.fromkeys(rows))
        self.records.append(RoleWaveReceipt(f.admission,prefix,final,onsets,prior,len(first),len(second),fallback,zero,
            f.admission.deferred,tuple(p.address for p in f.admission.routes if p.address not in delivered),
            unique(delivered),tuple(x for x in unique(second) if x not in first),
            sum(d.requested_dose for d in final.deliveries if d.tick>prefix.boundary),self._diagnostic))


@contextmanager
def observe_role_window(owner,bank,view,lease,input_source,records,*,mode='observe',phase=None,boundary=4,limit=8,prefix_observer=None):
    """Call inside upstream acquired-page role_session; no learning authority."""
    if mode not in ROLE_MODES or (phase is None)!=(mode!='phase_unread'):
        raise ValueError('invalid fixed role continuation')
    protocol=RoleProtocol(owner,bank,view,lease,input_source,phase=phase,prefix_observer=prefix_observer)
    underlying='unread_first' if mode=='phase_unread' else mode
    generic=[]
    with observe_window(owner,underlying,generic,boundary=boundary,limit=limit,protocol=protocol):
        yield
    if len(generic)!=len(protocol.records):
        raise RuntimeError('missing final role projection')
    records.extend(protocol.records)


@contextmanager
def role_wave_session(owner,bank,view,lease,input_source,*,mode='observe',phase=None,budget=2,max_gain=.1,boundary=4,limit=8,prefix_observer=None):
    """One existing RACR role_session and Blue single-window observer.

    No native Session is yielded. Each result is checked against the one
    ordinary RoleWindow.finish after MESH/SLL. One lease for all waves and
    token windows in this read-only request.
    """
    if mode!='clock' and mode not in ROLE_MODES:raise ValueError('unknown experiment arm')
    if mode=='clock' and (phase is not None or prefix_observer is not None):raise ValueError('clock control has no phase model or prefix observer')
    h=view.validate(lease,owner=owner,bank=bank)
    if not isinstance(input_source,HarmonicCode) or input_source.fingerprint!=h.fingerprint or input_source.layout!=h.layout:
        raise ValueError('input source differs from immutable lease')
    records=[];result={}
    before=bank.fingerprint()
    with role_session(owner,bank,view=view,lease=lease,budget=budget,max_gain=max_gain,record_dendrites=False) as windows:
        cm=nullcontext() if mode=='clock' else observe_role_window(owner,bank,view,lease,input_source,records,mode=mode,phase=phase,boundary=boundary,limit=limit,prefix_observer=prefix_observer)
        with cm:yield result
    view.validate(lease,owner=owner,bank=bank)
    if bank.fingerprint()!=before:raise RuntimeError('read changed authoritative bank')
    if mode!='clock':
        if len(windows)!=len(records):raise RuntimeError('one finish per role Window required')
        for i,(w,r) in enumerate(zip(windows,records,strict=True)):
            if (r.prior_windows!=i or not w['role_addressed'] or not w['acquired'] or w['activation_source']!=r.admission.activation_source
                    or w['position']!=r.admission.position or w['ca3']!=r.admission.ca3 or w['ticks']!=len(r.final.frames)
                    or len(w['deliveries'])!=len(r.final.deliveries)):
                raise RuntimeError('final role receipt mismatch')
            expected=[dict(record=p.address.record,role=p.address.role,zone=p.zone,geometry=digest_from_bits(p.geometry)) for p in r.admission.routes]
            if w['resonances']!=expected:raise RuntimeError('native readout metadata mutated')
    result.update(windows=tuple(windows),records=tuple(records))


def digest_from_bits(b):
    # native lane geometry is exactly little-endian FP32; Bits.sha has
    # shape/dtype identity, native digest has just canonical float32 bytes.
    from hashlib import sha256
    return sha256(b.data).hexdigest()
