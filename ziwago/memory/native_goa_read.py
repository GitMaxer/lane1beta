"""Read-only GOA extension of the *existing* live NKB3 geometry port.

This is a candidate computation boundary, not a second store, physical
actuator, training receipt or factual inference engine. The caller supplies
independently selected current role addresses and a trusted local provider.
Providers receive owned immutable numeric inputs, never the live owner/bank.
The fences detect stale/incorrect declared inputs and accidental mutation;
this is cooperative process-local integrity, not a sandbox for hostile code.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import json
from threading import RLock
from typing import Protocol

import numpy as np

from .native_knowledge_core import ROLES, PAIRS, NativeKnowledgeCore, digest
from .native_knowledge_coordinates import CoordinateView, CoordinateLease, RoleAddress
from .native_geometric_cognition import NKB2GeometryPort

SCHEMA = 'native-goa-read-v1'


def _require(test, why):
    if not test:
        raise ValueError(why)


def _pin(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _hash(value):
    _require(type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value), 'exact SHA256 required')
    return value


def _label(value, limit=128):
    _require(type(value) is str and 0 < len(value) <= limit and value.isprintable(), 'bounded explicit label required')
    return value


def _float(value):
    _require(type(value) in (float, int, np.float32, np.float64) and np.isfinite(value), 'finite real value required')
    return float(value)


def _tick(value):
    _require(type(value) is int and value >= 0, 'exact nonnegative physical tick required')
    return value


def _vector(value, shape):
    """Strict finite numeric copy; bytes-backed, not merely setflags(False)."""
    x = np.asarray(value)
    _require(x.shape == shape and x.dtype.kind in 'fiu' and np.isfinite(x).all(), 'finite numeric coordinates with exact shape required')
    z = np.ascontiguousarray(x, dtype='<f4')
    _require(np.isfinite(z).all(), 'finite represented coordinates required')
    return np.frombuffer(z.tobytes(), dtype='<f4').reshape(shape)


def _candidate_vector(value, shape):
    """Preserve declared FP32/64 candidate bytes; do not silently cast GOA."""
    a = np.asarray(value)
    _require(a.shape==shape and a.dtype in (np.dtype('<f4'),np.dtype('<f8')) and
             np.isfinite(a).all(),'finite FP32/64 candidate with exact shape required')
    z=np.ascontiguousarray(a)
    return np.frombuffer(z.tobytes(),dtype=z.dtype).reshape(shape)


def _exact_array_pin(value):
    a=np.asarray(value)
    return (a.dtype.str,a.shape,sha256(np.ascontiguousarray(a).tobytes()).hexdigest())


def _native_array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().contiguous().numpy()
    return np.asarray(value)


@dataclass(frozen=True)
class PageReference:
    """Exact current local page reference; event key is not physical proof."""
    role: str
    key: str
    revision: int
    page_sha: str
    event_key: str
    event_tick: int
    event_source: str
    zone: int
    field_sha: str

    def wire(self):
        return (self.role, self.key, self.revision, self.page_sha, self.event_key,
                self.event_tick, self.event_source, self.zone, self.field_sha)


@dataclass(frozen=True)
class OwnerReadState:
    """Observed boundary features; no claim that a particular lane fired."""
    tick: int
    phase: str
    energy: tuple[float, ...]
    recurrent: tuple[float, ...]
    chemistry: tuple[float, ...]

    @property
    def identity(self):
        return _pin((self.tick, self.phase, self.energy, self.recurrent, self.chemistry))


def capture_owner_read_state(owner, zones):
    """Read the same actual pre-event features as native NKB Window.

    No advance, pause, clock repair, implicit writes or assumed observations.
    Caller must own the synchronous read boundary (as for CoordinateView).
    """
    c, cortex = owner.chemistry, owner.moe_cortex
    start = _tick(c.tick)
    _require(cortex.n_columns == zones and _tick(cortex.global_clock_tick) == start,
             'native owner clocks/topology not aligned')
    phase = _label(str(c.phase))
    atp, ado = (_native_array(getattr(c, name)) for name in ('zone_atp', 'zone_ado'))
    _require(atp.shape == (zones,) and ado.shape == (zones,) and
             all(v.dtype.kind in 'fiu' and np.isfinite(v).all() and np.all((0 <= v) & (v <= 1))
                 for v in (atp, ado)), 'invalid observed local pools')
    energy = tuple(map(float, np.clip(atp * (1.-ado), 0., 1.)))
    previous = getattr(cortex, '_last_col_spikes', None)
    _require(previous is not None, 'missing native recurrence observation')
    recurrent = []
    for z in range(zones):
        v = previous.get(z)
        if v is None:
            recurrent.append(0.)  # native Window's unpopulated prior frame control
        else:
            a = _native_array(v)
            _require(a.dtype.kind in 'fbiu' and np.isfinite(a).all(), 'invalid observed recurrence')
            recurrent.append(float(np.count_nonzero(a) / a.size) if a.size else 0.)
    chemistry = tuple(float(np.clip(_float(getattr(c.s, k)) / 2., 0., 1.)) for k in ('ach','ne','da','ht'))
    _require(_tick(c.tick) == start and _tick(cortex.global_clock_tick) == start and str(c.phase) == phase,
             'native owner advanced during read')
    return OwnerReadState(start, phase, energy, tuple(recurrent), chemistry)


@dataclass(frozen=True)
class ProviderIdentity:
    name: str
    generation: str
    def __post_init__(self):
        _label(self.name); _hash(self.generation)


@dataclass(frozen=True, eq=False)
class RoleCandidate:
    role: str
    values: np.ndarray


@dataclass(frozen=True, eq=False)
class PairCandidate:
    pair_index: int
    values: np.ndarray


@dataclass(frozen=True, eq=False)
class GOAProposal:
    """Only geometry. Provider never returns an action or factual receipt."""
    request_sha: str
    provider: ProviderIdentity
    status: str  # 'candidate' or 'abstained'
    coordinates: tuple[RoleCandidate, ...] = ()
    interactions: tuple[PairCandidate, ...] = ()
    reason: str = 'none'


@dataclass(frozen=True, eq=False)
class GOAReadInput:
    request_sha: str
    provider: ProviderIdentity
    source_sha: str
    lineage: str
    bank_sha: str
    bank_revision: int
    context_epoch: int
    geometry_sha: str
    references: tuple[PageReference, ...]
    widths: tuple[int, ...]
    pair_widths: tuple[int, ...]
    fields: tuple[np.ndarray, ...]
    active_roles: tuple[str, ...]
    active_pairs: tuple[int, ...]
    active_zones: tuple[int, ...]
    weights: tuple[float, ...]
    owner_state: OwnerReadState
    budget: int
    requested_budget: int
    requested_coverage: float
    role_demand: tuple[tuple[str,float], ...]
    candidate_pairs: tuple[PairCandidate, ...]

    def identity(self):
        return _pin((SCHEMA, self.provider.name,self.provider.generation,self.source_sha,self.lineage,
                     self.bank_sha,self.bank_revision,self.context_epoch,self.geometry_sha,
                     [r.wire() for r in self.references],self.widths,self.pair_widths,
                     [digest(f) for f in self.fields],self.active_roles,self.active_pairs,
                     self.active_zones,self.weights,self.owner_state.identity,self.budget,
                     self.requested_budget,self.requested_coverage,self.role_demand,
                     [(v.pair_index,_exact_array_pin(v.values)) for v in self.candidate_pairs]))


class GeometryProvider(Protocol):
    """Supply only a bounded candidate over the explicitly admitted read.

    A concrete provider independently qualifies its own geometry/fit policy;
    generation identifies that frozen policy. This interface cannot authorize
    native delivery, update, reward, source observation, or a token.
    """
    @property
    def identity(self) -> ProviderIdentity: ...
    def evaluate(self, request: GOAReadInput) -> GOAProposal: ...


class IdentityReadProvider:
    """Strong stock numerical comparator, not a claim of learned GOA."""
    identity = ProviderIdentity('native-page-pairs', _pin((SCHEMA,'current-nkb3-pairs')))

    def evaluate(self, request):
        return GOAProposal(request.request_sha, self.identity, 'candidate',
                           tuple(RoleCandidate(r,request.fields[ROLES.index(r)]) for r in request.active_roles),
                           request.candidate_pairs) if request.active_roles else GOAProposal(
                               request.request_sha, self.identity,'abstained',reason='no-active-role')


def _sanitize(proposal, request):
    _require(type(proposal) is GOAProposal and proposal.request_sha == request.request_sha and
             proposal.provider == request.provider and type(proposal.provider) is ProviderIdentity,
             'wrong selected request or provider generation')
    _require(proposal.status in ('candidate','abstained'), 'candidate status only')
    _label(proposal.reason,256)
    _require(type(proposal.coordinates) is tuple and type(proposal.interactions) is tuple and
             len(proposal.coordinates) <= 3 and len(proposal.interactions) <= 3,
             'bounded candidate inventory')
    if proposal.status == 'abstained':
        _require(not proposal.coordinates and not proposal.interactions, 'abstention cannot carry alternatives')
    else:
        _require(bool(proposal.coordinates or proposal.interactions), 'empty candidate')
    fields, pairs, seen = [], [], set()
    for r in proposal.coordinates:
        _require(type(r) is RoleCandidate and r.role in request.active_roles and r.role not in seen,
                 'candidate changed/deferred or duplicate source role')
        seen.add(r.role); fields.append(RoleCandidate(r.role, _candidate_vector(r.values,(request.widths[ROLES.index(r.role)],))))
    seen.clear()
    for p in proposal.interactions:
        _require(type(p) is PairCandidate and type(p.pair_index) is int and p.pair_index in request.active_pairs and p.pair_index not in seen,
                 'candidate changed/deferred or duplicate interaction')
        seen.add(p.pair_index); pairs.append(PairCandidate(p.pair_index,_candidate_vector(p.values,(request.pair_widths[p.pair_index],))))
    return GOAProposal(request.request_sha,request.provider,proposal.status,tuple(fields),tuple(pairs),proposal.reason)


def _proposal_pin(proposal):
    return _pin((proposal.request_sha,proposal.provider.name,proposal.provider.generation,
                 proposal.status,proposal.reason,[(v.role,_exact_array_pin(v.values)) for v in proposal.coordinates],
                 [(v.pair_index,_exact_array_pin(v.values)) for v in proposal.interactions]))


@dataclass(frozen=True, eq=False)
class GOAReadReceipt:
    request: GOAReadInput
    proposal: GOAProposal
    proposal_sha: str
    reference_status: str = 'current-local-page-references'

    @property
    def physical_delivery(self): return False
    @property
    def execution_permitted(self): return False
    @property
    def native_utility_qualified(self): return False
    @property
    def factual_inference_permitted(self): return False


class NativeGOARead:
    """Single owner, current bank/view, optional computation only.

    An existing valid lease is not permission to choose other addresses.
    `selected` comes separately from the caller's trusted source selection;
    equality is exact role/page/revision/event/field/issuer, not similarity.
    For mixed-role leases the assembled result remains a hypothesis, never a
    new fact. No Session.learn_observed/open/generation is invoked here.
    """
    def __init__(self, owner, bank, view, *, retained_receipts=16):
        _require(type(bank) is NativeKnowledgeCore and type(view) is CoordinateView,
                 'exact current NKB owner and view required')
        _require(type(retained_receipts) is int and 1 <= retained_receipts <= 64,'bounded read receipts')
        view._guard(owner,bank)
        self._owner,self._bank,self._view = owner,bank,view
        self._port = NKB2GeometryPort(owner,bank,view)
        self._issued = deque(maxlen=retained_receipts)
        self._lock = RLock()

    def _references(self, lease, selected):
        _require(type(lease) is CoordinateLease and type(selected) is tuple and len(selected)==3 and
                 all(type(a) is RoleAddress for a in selected) and selected==lease.addresses,
                 'wrong selected source addresses')
        h = self._view.validate(lease,owner=self._owner,bank=self._bank)
        refs = []
        for role,a in zip(ROLES,selected,strict=True):
            page = self._view._page(a.key)
            field = self._view._field(a,role)
            _require(page.layout==self._bank.layout and digest(field)==a.field_sha and
                     (page.revision,page.fingerprint,page.event)==(a.revision,a.page_sha,a.event), 'stale current page reference')
            # Native Page.event is a compact local address, not a physical
            # receipt. Reject inconsistent metadata; do not certify its origin.
            parts = page.event.split(':')
            _require(len(parts)==3 and all(p.isascii() for p in parts), 'invalid local event reference')
            try:
                tick, zone = int(parts[0]), int(parts[1])
            except ValueError as exc:
                raise ValueError('invalid local event clock/zone') from exc
            _require(str(tick)==parts[0] and str(zone)==parts[1] and 0<=zone<self._bank.zones and
                     0<=tick<=self._bank._last_event_tick[zone] and zone==page.zone and
                     _hash(parts[2])==page.code.fingerprint, 'inconsistent current page/event reference')
            refs.append(PageReference(role,a.key,a.revision,a.page_sha,a.event,tick,parts[2],zone,a.field_sha))
        return h,tuple(refs)

    def _check_current(self, request, lease, selected, provider):
        h, refs = self._references(lease,selected)
        _require(provider.identity==request.provider and type(provider.identity) is ProviderIdentity and
                 self._bank.fingerprint()==request.bank_sha and self._view._geometry_pin==request.geometry_sha and
                 h.fingerprint==request.source_sha and refs==request.references and
                 lease.bank_revision==request.bank_revision and lease.context_epoch==request.context_epoch and
                 lease.lineage==request.lineage and capture_owner_read_state(self._owner,self._bank.zones)==request.owner_state and
                 request.identity()==request.request_sha, 'source, provider or owner read boundary changed')

    def read(self, lease, *, selected, provider, role_demand, max_budget, coverage=1.):
        """Derive current actual ZAP once; dispatch immutable data-only query."""
        with self._lock:
            identity = provider.identity
            _require(type(identity) is ProviderIdentity, 'explicit provider generation required')
            h, refs = self._references(lease,selected)
            bank_sha = self._bank.fingerprint()
            state = capture_owner_read_state(self._owner,self._bank.zones)
            _require(all(r.event_tick <= state.tick for r in refs), 'local page event is ahead of physical owner')
            p = self._port.adapt(lease,state.energy,state.recurrent,state.chemistry,role_demand,
                                 max_budget=max_budget,coverage=coverage)
            # Non-awake owners cannot request optional physical delivery. A
            # geometry-only score must not pretend to be a native event plan.
            active = tuple(r.address.role for r in p.role_plan.routes) if state.phase=='awake' else ()
            pair_indices = p.role_plan.interaction_indices if active else ()
            sketches = self._port.interaction(lease,p.activation) if active else ()
            candidate_pairs = tuple(PairCandidate(x.pair_index,_vector(x.sketch,(self._bank.layout.pairs[x.pair_index],))) for x in sketches)
            _require(tuple(x.pair_index for x in candidate_pairs)==pair_indices,'wrong selected interaction inventory')
            req = GOAReadInput('',identity,h.fingerprint,lease.lineage,bank_sha,lease.bank_revision,
                               lease.context_epoch,self._view._geometry_pin,refs,tuple(h.layout.roles),tuple(h.layout.pairs),
                               tuple(_vector(f,(n,)) for f,n in zip(h.fields,h.layout.roles,strict=True)),active,pair_indices,
                               tuple(p.activation.zones) if active else (),tuple(p.activation.weights) if active else (),
                               state,p.budget,max_budget,_float(coverage),tuple((r,_float(role_demand[r])) for r in ROLES),candidate_pairs)
            # Only the derived copy goes to provider, never owner/view/bank.
            from dataclasses import replace
            req = replace(req,request_sha=req.identity())
            self._check_current(req,lease,selected,provider)
            try:
                reply = (provider.evaluate(req) if active else GOAProposal(req.request_sha,identity,'abstained',reason='no-active-role'))
                proposal = _sanitize(reply,req)
            finally:
                # Also recheck failure paths; a callback cannot turn a changed
                # read generation into a reusable receipt by throwing.
                self._check_current(req,lease,selected,provider)
            result = GOAReadReceipt(req,proposal,_proposal_pin(proposal))
            self._issued.append(result)
            return result

    def current(self, receipt, *, lease, selected, provider):
        """Revalidate an actual bounded issued receipt, no claimed fact/action."""
        with self._lock:
            try:
                _require(type(receipt) is GOAReadReceipt and any(x is receipt for x in self._issued), 'not issued by this reader')
                self._check_current(receipt.request,lease,selected,provider)
                candidate = _sanitize(receipt.proposal,receipt.request)
                return receipt.proposal_sha==_proposal_pin(candidate)
            except (ValueError,TypeError,AttributeError,RuntimeError,IndexError):
                return False
