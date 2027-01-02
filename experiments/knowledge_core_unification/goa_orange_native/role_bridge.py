"""GOA-Orange → existing NKB2/role-addressed post-CA3 port.

The local atlas can choose live typed addresses, but cannot write a canonical
field, mint a page, force ZAP, inject answer scores, schedule new physical ticks
or become a second decoder. The atlas digest is an advisory selection ID; it
is *not* authority over the native bank. This adapter does not invent a mapping
from detached KnowledgeBody source receipts to acquired NKB1 roles.

A receipt verifies the observed role/lane identity and actual native frame join
under the existing exclusive scope. It is not proof of semantic usefulness,
causality, successful learning, or even a source-specific spike effect. The
caller still owns native evaluation rollback and independent A/B comparisons.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isfinite

import numpy as np

from ziwago.memory.native_knowledge_core import ROLES, PAIRS, digest, number
from ziwago.memory.native_knowledge_coordinates import CoordinateLease, RoleAddress
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from ziwago.memory.native_role_resonance import PhaseGOA
from ziwago.memory import native_knowledge_port as port


class ReadAuditError(ValueError):
    """No receipt is issued for a malformed/unqualified role trace."""


def _check(ok, why):
    if not ok:
        raise ReadAuditError(why)


def _sha(v):
    return isinstance(v, str) and len(v) == 64 and not set(v) - set('0123456789abcdef')


def _seal(v):
    return sha256(json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _int(v):
    return type(v) is int and v >= 0


@dataclass(frozen=True)
class RolePin:
    role: str
    key: str
    page_revision: int
    page_sha: str
    event: str
    field_sha: str
    zone: int
    lane_sha: str

    @property
    def kind(self):
        # Stock PhaseGOA.order only consumes this role label.
        return self.role


@dataclass(frozen=True, eq=False)
class PreparedRoleRead:
    """One temporary selection; h64 comes entirely from its native lease."""
    lease: CoordinateLease
    atlas_digest: str  # Caller-declared selection ID, NOT a factual proof.
    source: str
    role_pins: tuple[RolePin, ...]
    bank_fingerprint: str
    selection_pin: str


def _role_pins(adapter, lease, h):
    pages = {p.key: p for p in adapter.bank.pages}
    pins = []
    for i, a in enumerate(lease.addresses):
        page = pages[a.key]
        v = np.zeros(64, dtype=np.float32)
        v[adapter.bank.layout.slices[i]] = h.fields[i]
        pins.append(RolePin(a.role, a.key, a.revision, a.page_sha, a.event,
                            a.field_sha, page.zone, digest(v)))
    return tuple(pins)


def _selection_pin(lease, atlas_digest, source, role_pins, bank_fingerprint):
    return _seal([lease.lineage, lease.bank_revision, lease.context_epoch, atlas_digest,
                  source, [vars(p) for p in role_pins], bank_fingerprint])


def prepare_native_read(adapter, role_addresses, *, atlas_digest):
    """Use exactly one live RoleAddress per canonical role, in canonical order.

    Never accept arbitrary transformed 64D coordinates or detached atlas facts.
    CoordinateView.compose is the existing authority for the structural read.
    A stale/foreign address or ambiguous atlas selection must be resolved by the
    caller before this function; no automatic fallback or lookup is performed.
    """
    _check(isinstance(adapter, NKB2GeometryPort), 'existing native adapter required')
    _check(_sha(atlas_digest), 'advisory atlas digest must be SHA256')
    refs = tuple(role_addresses)
    _check(len(refs) == 3 and all(isinstance(a, RoleAddress) for a in refs)
           and tuple(a.role for a in refs) == ROLES, 'three ordered live RoleAddresses required')
    before = adapter.bank.fingerprint()
    lease = adapter.view.compose(*refs)
    h = adapter.validate(lease)
    pins = _role_pins(adapter, lease, h)
    _check(adapter.bank.fingerprint() == before, 'HKB changed during selection')
    seal = _selection_pin(lease, atlas_digest, h.fingerprint, pins, before)
    return PreparedRoleRead(lease, atlas_digest, h.fingerprint, pins, before, seal)


def _validate(adapter, read, *, check_bank=True):
    _check(isinstance(adapter, NKB2GeometryPort) and type(read) is PreparedRoleRead,
           'prepared native selection required')
    h = adapter.validate(read.lease)
    pins = _role_pins(adapter, read.lease, h)
    _check(read.role_pins == pins and read.source == h.fingerprint and _sha(read.atlas_digest)
           and (not check_bank or read.bank_fingerprint == adapter.bank.fingerprint())
           and read.selection_pin == _selection_pin(read.lease, read.atlas_digest, read.source,
                                                    pins, read.bank_fingerprint),
           'stale or altered native selection')
    return h


@dataclass(frozen=True)
class RoleExposure:
    """An exact role pulse attempt and its independent native-frame join."""
    role: RolePin
    tick: int
    dose: float
    base_sha: str
    afferent_sha: str
    energy: float
    status: str
    spikes_sha: str | None
    mesh_sha: str | None
    final_source_sha: str | None


@dataclass(frozen=True)
class WindowRead:
    position: int
    start: int
    ticks: int
    ca3_sha: str
    planned: tuple[RolePin, ...]
    deferred: tuple[RolePin, ...]
    exposures: tuple[RoleExposure, ...]
    active_pairs: tuple[int, ...]
    operator_calls: int

    @property
    def joined_roles(self):
        return tuple(r.role for r in self.planned
                     if any(e.role == r and e.status == 'joined_effective_dose' for e in self.exposures))


@dataclass(frozen=True)
class NativeReadReceipt:
    """A detached transport receipt; does not confer any action or learning."""
    selection_pin: str
    atlas_digest: str
    lineage: str
    native_source: str
    bank_fingerprint: str
    bank_revision: int
    context_epoch: int
    role_pins: tuple[RolePin, ...]
    mode: str
    phase_pin: str
    windows: tuple[WindowRead, ...]
    native_utility_qualified: bool = field(default=False, init=False)
    execution_permitted: bool = field(default=False, init=False)

    @property
    def count_effective_joins(self):
        return sum(e.status == 'joined_effective_dose'
                   for w in self.windows for e in w.exposures)

    @property
    def operator_calls(self):
        return sum(w.operator_calls for w in self.windows)

    def wire(self):
        """Compact audit serialization, with one role-pin table and typed index
        references. It carries no owner lease or runtime execution authority.
        """
        out = dict(version='goa.orange.native.read.v1',selection_pin=self.selection_pin,
                   atlas_digest=self.atlas_digest,lineage=self.lineage,native_source=self.native_source,
                   bank_fingerprint=self.bank_fingerprint,bank_revision=self.bank_revision,
                   context_epoch=self.context_epoch,mode=self.mode,phase_pin=self.phase_pin,
                   role_pins=[vars(p) for p in self.role_pins],
                   native_utility_qualified=False,execution_permitted=False,windows=[])
        idx = {p:i for i,p in enumerate(self.role_pins)}
        for w in self.windows:
            out['windows'].append(dict(position=w.position,start=w.start,ticks=w.ticks,ca3_sha=w.ca3_sha,
                planned=[idx[p] for p in w.planned],deferred=[idx[p] for p in w.deferred],
                active_pairs=list(w.active_pairs),operator_calls=w.operator_calls,
                exposures=[dict(role_index=idx[e.role],tick=e.tick,dose=e.dose,base_sha=e.base_sha,
                                afferent_sha=e.afferent_sha,energy=e.energy,status=e.status,
                                spikes_sha=e.spikes_sha,mesh_sha=e.mesh_sha,final_source_sha=e.final_source_sha)
                           for e in w.exposures]))
        return json.dumps(out,sort_keys=True,separators=(',', ':'),allow_nan=False).encode()


def _phase_groups(read, weights, phase, position):
    # Audit the role order with the same stock policy, retaining only immutable
    # role pins instead of duplicating 64D payloads for all windows.
    groups = {z: [] for z in weights}
    for p in read.role_pins:
        if p.zone in weights and weights[p.zone] > 0:
            groups[p.zone].append(p)
    return {z: phase.order(position, tuple(pins)) if phase is not None else tuple(pins)
            for z, pins in groups.items()}


def _audit_window(adapter, read, window, mode, budget, max_gain, phase):
    """Audit *internally captured* existing native role window rows. This schema
    check alone cannot authenticate a caller-created/synthetic native trace.
    """
    _check(window['role_addressed'] is True and window['acquired'] is True
           and window['activation_source'] == read.source
           and type(window['operator_calls']) is int and window['operator_calls'] == 0,
           'role transport fell back or changed source')
    pos, start, ticks = (window[k] for k in ('position', 'start', 'ticks'))
    _check(all(_int(i) for i in (pos, start, ticks)) and _sha(window['ca3']),
           'invalid native clock or CA3 identity')
    zones = tuple(window['active']); raw_weights = tuple(window['weights']); energies = tuple(window['energy'])
    _check(len(zones) == len(raw_weights) <= budget and len(set(zones)) == len(zones)
           and all(_int(z) and z < adapter.bank.zones for z in zones)
           and len(energies) == adapter.bank.zones, 'invalid activation budget')
    energies = tuple(number(e) for e in energies)
    weights = dict(zip(zones, map(number, raw_weights), strict=True))
    _check(all(energies[z] >= adapter.bank.min_energy for z in zones), 'inactive energy was activated')
    planned = tuple(p for p in read.role_pins if weights.get(p.zone, 0) > 0)
    deferred = tuple(p for p in read.role_pins if p not in planned)
    observed = tuple((x['record'], x['role'], x['zone'], x['geometry']) for x in window['resonances'])
    _check(observed == tuple((p.key, p.role, p.zone, p.lane_sha) for p in planned)
           and tuple((x['record'], x['role']) for x in window['deferred']) == tuple((p.key, p.role) for p in deferred),
           'native plan does not match exact role pins')
    active_roles = {ROLES.index(p.role) for p in planned}
    pairs = tuple(k for k, (i, j) in enumerate(PAIRS) if i in active_roles and j in active_roles)
    _check(tuple(window['eligible_pairs']) == pairs, 'interaction eligibility changed')
    _check(window['phase_calibrated'] is bool(phase is not None and pos in dict(phase.ranks)),
           'unexpected time/phase calibration')
    by_frame = {}
    prior_tick = start
    for f in window['frames']:
        t = f['tick']; active = tuple(f['active'])
        _check(_int(t) and prior_tick < t <= start + ticks
               and len(set(active)) == len(active) and all(_int(z) and z < adapter.bank.zones for z in active)
               and all(_sha(f[k]) for k in ('spikes','mesh','final_source')), 'invalid native frame identity')
        by_frame[t] = f
        prior_tick = t
    groups = _phase_groups(read, weights, phase, pos)
    pin_by_role = {p.role: p for p in planned}
    exposures = []; seen = set()
    for d in window['deliveries']:
        t, z = d['tick'], d['zone']; kind = d['kind']
        _check(_int(t) and start < t <= start + ticks and _int(z) and (t, z) not in seen,
               'non-native or duplicate role pulse time')
        seen.add((t,z))
        group = groups.get(z, ())
        _check(group and kind in pin_by_role, 'unplanned or fallback role pulse')
        # Same role slots; no route replay, reordering, or transformed geometry
        # outside the phase policy already used by the stock port.
        expected = group[(t-start-1 + 5*pos + 3*z) % len(group)]
        pin = pin_by_role[kind]
        _check((d['record'],kind,z,d['tile'],d['geometry'],d['lane_count']) ==
               (pin.key,pin.role,pin.zone,0,pin.lane_sha,len(group)) and expected.kind == kind
               and expected.key == pin.key and expected.lane_sha == pin.lane_sha,
               'role/lane/source or time-slot identity mismatch')
        _check(_sha(d['base']) and _sha(d['afferent']), 'invalid afferent identity')
        dose, base_norm, energy = d['dose'], d['base_norm'], number(d['energy'])
        _check(not isinstance(dose,bool) and isinstance(dose,(int,float)) and isfinite(dose) and dose >= 0
               and not isinstance(base_norm,bool) and isinstance(base_norm,(int,float)) and isfinite(base_norm) and base_norm >= 0
               and dose <= base_norm * max_gain + 1e-10, 'invalid physical dose')
        if dose > 0:
            _check(mode != 'observe' and energy >= adapter.bank.min_energy,
                   'dose exceeded observation or metabolic admission')
        if dose == 0:
            _check(d['base'] == d['afferent'], 'zero-dose changed afferent')
        frame = by_frame.get(t); joined = frame is not None and z in frame['active']
        if dose == 0:
            status = 'zero_dose'
        elif d['base'] == d['afferent']:
            status = 'ineffective_dose'
        elif not joined:
            status = 'unjoined_dose'
        else:
            status = 'joined_effective_dose'
        exposures.append(RoleExposure(pin,t,float(dose),d['base'],d['afferent'],energy,status,
                                      frame['spikes'] if joined else None,
                                      frame['mesh'] if joined else None,
                                      frame['final_source'] if joined else None))
    positive = {e.role for e in exposures if e.dose > 0}
    expected_missing = tuple((p.key,p.role) for p in planned if p not in positive)
    _check(tuple((x['record'],x['role']) for x in window['undelivered']) == expected_missing,
           'native undelivered mask mismatch')
    return WindowRead(pos,start,ticks,window['ca3'],planned,deferred,tuple(exposures),pairs,window['operator_calls'])


@contextmanager
def open_native_read(adapter, read, *, mode='observe', budget=1, max_gain=.1, fit_pairs=()):
    """Use the existing RACR role-addressed transport. Observation is default.

    Active modes C/CB require an explicit choice. Calibration pairs, if used,
    are independent FIT-only native matched dose/contrast observations supplied
    by the caller, not answer labels; the stock PhaseGOA owns phase ordering.
    No training/lesson session is yielded. The result list remains empty until
    all source and transport checks pass. No automatic retries or extra ticks.
    """
    # Reuse the stock session's full-bank preflight fingerprint below;
    # avoid needless whole-page JSON serialization before it.
    _validate(adapter, read, check_bank=False)
    _check(mode in ('observe','C','CB'), 'no collapsed/native-score or unknown mode')
    _check(type(budget) is int and 1 <= budget <= adapter.bank.zones, 'invalid activation budget')
    max_gain = number(max_gain,0,.2)
    rows = tuple(fit_pairs)
    phase = PhaseGOA.fit(rows) if rows else None
    phase_pin = _seal([phase.ranks, phase.evidence] if phase is not None else [])
    result = []
    # NKB2GeometryPort.open delegates to stock role_session; that scope
    # preserves the port's owner, native scheduler, chemistry and decoder.
    with adapter.open(read.lease, mode=mode, budget=budget, max_gain=max_gain,
                      phase=phase, record_dendrites=False) as captured:
        session = port._SESSION.get()  # Read existing native scope; never expose or mutate it.
        _check(session is not None and session.owner is adapter.owner and session.core is adapter.bank
               and session.core_revision == read.lease.bank_revision
               and session.source.fingerprint == read.source
               and session.core_before == read.bank_fingerprint,
               'stock session bank/source no longer matches prepared geometry')
        yield result
    _validate(adapter, read)
    _check(not result, 'caller altered receipt list')
    audited = tuple(_audit_window(adapter, read, row, mode, budget, max_gain, phase)
                    for row in captured)
    _check(all(b.position == a.position+1 and b.start >= a.start+a.ticks
               for a,b in zip(audited,audited[1:])), 'nonlinear/overlapping native request')
    result.append(NativeReadReceipt(read.selection_pin,read.atlas_digest,read.lease.lineage,
                                    read.source,read.bank_fingerprint,read.lease.bank_revision,
                                    read.lease.context_epoch,read.role_pins,mode,phase_pin,audited))
