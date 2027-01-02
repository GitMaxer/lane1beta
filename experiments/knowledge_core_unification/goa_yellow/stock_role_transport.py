"""Prospective join to stock RACR/NKB role plan and receiver receipt audit.

Only one native CoordinateLease (object/relation/context) is expressible at
this stock seam. GOA may not force the scheduler, replace the port Window,
collapse graph paths, or establish HKB->native identity by geometric proximity.
All functions here are detached read-only admission/audit, with no execution
capability. A live local owner must authenticate page/graph associations and
physical observations independently; serialized dicts/Events are not proof.
"""
from dataclasses import dataclass
import math

from .goa_native import (GeometryResult, Readout, Request, ObservedLane,
                         VERIFIED, _int, _sha, _unit_scalar)

MAX_WINDOW_TICKS = 1024


@dataclass(frozen=True, slots=True)
class StockRoleMatch:
    request: Request
    seal: str
    lineage: str
    bank_revision: int
    context_epoch: int
    source: str
    routes: tuple[ObservedLane, ...]
    active: tuple[int, ...]
    weights: tuple[float, ...]
    energy: tuple[float, ...]
    gain: tuple[float, ...]
    min_energy: float
    pairs: tuple[int, ...]

    @property
    def execution_permitted(self):
        return False


def match_stock_role_plan(adapter: Readout, ticket: GeometryResult, *, owner,
                          bank, view, lease, activation, qualify_owner):
    """Consume a live graph lease, then compare exactly to current stock plan.

    `qualify_owner(snapshot, owner, bank)` is the local authority's actual
    graph-owner/native-owner association, mandatory even for equal bytes.
    No default lookup by name/cosine exists. The native CoordinateView itself
    authenticates its issuer/address/geometry scope. The native plan is never
    executed or modified here. Any deferred, extra or unordered lane refuses.
    """
    from ziwago.memory.native_knowledge_coordinates import plan_role_read
    if type(adapter) is not Readout or type(ticket) is not GeometryResult:
        raise ValueError("live graph readout lease required")
    if (ticket.request.status not in VERIFIED or qualify_owner is None or
        qualify_owner(ticket.request.snapshot, owner, bank) is not True):
        adapter.close()
        raise ValueError("missing current graph/native owner association")
    plan = adapter.consume_native(ticket)
    code = view.validate(lease, owner=owner, bank=bank)
    stock = plan_role_read(view, lease, activation)
    if (stock.deferred or len(stock.routes) != len(plan.entries) or
            not stock.routes or stock.operator_calls != 0):
        raise ValueError("GOA route not expressible as one complete stock role plan")
    for expected, route in zip(plan.entries, stock.routes):
        pin, lane, address = expected.pin, route.lane, route.address
        if (pin.page_key, pin.page_revision, pin.page_sha, pin.page_event,
            pin.zone, pin.kind, pin.tile, pin.weight, pin.values64) != (
                address.key, address.revision, address.page_sha, address.event,
                route.zone, address.role, lane.index, lane.weight,
                lane.values.astype('<f4',copy=False).tobytes()):
            raise ValueError("ordered GOA/native page-role route mismatch")
        if (lane.record != address.key or lane.kind != address.role or
            expected.lane.record != lane.record or expected.lane.kind != lane.kind):
            raise ValueError("stock role address mismatch")
    view.validate(lease, owner=owner, bank=bank)
    if qualify_owner(ticket.request.snapshot, owner, bank) is not True:
        raise ValueError("graph/native owner association changed during handoff")
    return StockRoleMatch(plan.request, plan.seal, stock.lineage,
            stock.bank_revision, stock.context_epoch, code.fingerprint,
            tuple(e.pin for e in plan.entries), activation.zones, activation.weights,
            activation.energy, tuple(bank.gain(z) for z in range(bank.zones)),
            bank.min_energy, stock.interaction_indices)


@dataclass(frozen=True, slots=True)
class WindowAudit:
    """Matched receipt counts; never authenticates event origin or semantics."""
    planned_roles: int
    positive_roles: int
    checked_deliveries: int
    positive_deliveries: int
    matched_event_rows: int
    matched_event_roles: int
    ticks: int
    event_rows_supplied: bool

    @property
    def execution_permitted(self):
        return False


def audit_stock_window(match: StockRoleMatch, window, *, owner, bank, view,
                       lease, current_snapshot, qualify_owner, max_gain,
                       events=None, max_ticks=64) -> WindowAudit:
    """Check receipt parity from actual local RoleWindow capture if available.

    The prospective Match must still be current. This exact contract is only
    for acquired, unmodified, non-phase-reordered stock role transport. A
    zero-dose row isn't a delivery. Frame SHA values are integrity fields,
    never local spike/mesh counts. `events`, if supplied, must be authenticated
    native local observer output (Event values alone don't prove occurrence).
    This audit does not establish a causal content effect or equal A/B cost.
    """
    from ziwago.memory.native_knowledge_core import Event
    if (type(match) is not StockRoleMatch or type(window) is not dict or
            type(max_ticks) is not int or not 1 <= max_ticks <= MAX_WINDOW_TICKS or
            not 0 <= _unit_scalar(max_gain) <= .20):
        raise ValueError("bounded stock receipt audit required")
    def guard():
        h = view.validate(lease,owner=owner,bank=bank)
        if (current_snapshot() != match.request.snapshot or
                qualify_owner is None or
                qualify_owner(match.request.snapshot,owner,bank) is not True or
                lease.lineage != match.lineage or lease.bank_revision != match.bank_revision or
                lease.context_epoch != match.context_epoch or bank.revision != match.bank_revision or
                h.fingerprint != match.source or bank.min_energy != match.min_energy or
                tuple(bank.gain(z) for z in range(bank.zones)) != match.gain):
            raise ValueError("stale graph/native owner role receipt")
    guard()
    if (window.get('role_addressed') is not True or window.get('acquired') is not True or
        window.get('phase_calibrated') is not False or window.get('activation_source') != match.source or
        window.get('operator_calls') != 0 or window.get('deferred') != [] or
        tuple(window.get('eligible_pairs', ())) != match.pairs or
        tuple(window.get('active', ())) != match.active or tuple(window.get('weights', ())) != match.weights or
        tuple(window.get('energy', ())) != match.energy):
        raise ValueError("stock role activation/receipt mismatch")
    _sha(window['ca3'])
    start, position, ticks = (_int(window[k]) for k in ('start','position','ticks'))
    frames, deliveries = window.get('frames'), window.get('deliveries')
    if (not 1 <= ticks <= max_ticks or type(frames) not in (tuple,list) or len(frames) != ticks or
            type(deliveries) not in (tuple,list) or len(deliveries)>ticks*len(match.active)):
        raise ValueError("bounded contiguous physical frames required")
    frame_by = {}
    for expected_tick, frame in zip(range(start+1,start+ticks+1),frames):
        if type(frame) is not dict or _int(frame['tick']) != expected_tick:
            raise ValueError("noncontiguous frame receipt")
        for k in ('spikes','mesh','final_source'):
            _sha(frame[k])
        frame_by[expected_tick]=frame
    expected_rows=[dict(record=p.page_key,role=p.kind,zone=p.zone,geometry=p.geometry_sha)
                   for p in match.routes]
    if window.get('resonances') != expected_rows:
        raise ValueError("role reordering/source or geometry mismatch")
    by_zone={z:tuple(p for p in match.routes if p.zone==z) for z in match.active}
    positive={};seen=set();positive_roles=set();last=start
    for row in deliveries:
        if type(row) is not dict:
            raise ValueError("delivery row required")
        t,z=_int(row['tick']),_int(row['zone'])
        frame=frame_by.get(t);group=by_zone.get(z,())
        if (not group or frame is None or z not in frame['active'] or t<last or (t,z) in seen):
            raise ValueError("unselected/replayed or foreign local delivery")
        last=t;seen.add((t,z))
        # Stock Window.afferent selection order, not an externally forced GOA order.
        p=group[(t-start-1+5*position+3*z)%len(group)]
        if (row['record'],row['kind'],_int(row['tile']),row['geometry'],_int(row['lane_count'])) != (
            p.page_key,p.kind,p.tile,p.geometry_sha,len(group)):
            raise ValueError("stock chronological role selection mismatch")
        _sha(row['base']);_sha(row['afferent'])
        dose,bnorm,e=row['dose'],row['base_norm'],row['energy']
        if (type(dose) not in (float,int) or type(bnorm) not in (float,int) or
            not math.isfinite(dose) or not math.isfinite(bnorm) or min(dose,bnorm)<0):
            raise ValueError("finite actual dose/base norm required")
        e=_unit_scalar(e)
        if dose==0:
            if row['base']!=row['afferent']:
                raise ValueError("zero dose changed afferent")
            continue
        expected=bnorm*min(max_gain,match.gain[z])*min(e,match.energy[z])*p.weight
        if (row['base']==row['afferent'] or bnorm<=0 or e<match.min_energy or
            not math.isclose(dose,expected,rel_tol=1e-7,abs_tol=1e-12)):
            raise ValueError("positive dose inconsistent with stock physical cap")
        positive[t,z]=p
        positive_roles.add((p.page_key,p.kind,p.tile,p.zone))
    expected_undelivered=[r for r in expected_rows if
        (r['record'],r['role'],0,r['zone']) not in positive_roles]
    if window.get('undelivered') != expected_undelivered:
        raise ValueError("incorrect missing-role accounting")
    event_roles=set();event_rows=0
    if events is not None:
        if type(events) is not tuple or len(events)>len(seen):
            raise ValueError("bounded local event receipt tuple required")
        e_seen=set()
        for event in events:
            if type(event) is not Event:
                raise ValueError("native local Event values required")
            key=event.tick,event.zone
            if (key in e_seen or key not in seen or event.source!=match.source):
                raise ValueError("foreign/replayed local event")
            e_seen.add(key)
            if key not in positive:
                continue
            p=positive[key]
            if event.read_record!=p.page_key:
                raise ValueError("local event record mismatch")
            if event.local_delivery and event.energy>=match.min_energy and event.spikes>0 and event.mesh_tags>0:
                event_rows+=1;event_roles.add((p.page_key,p.kind,p.tile,p.zone))
    guard()
    return WindowAudit(len(match.routes),len(positive_roles),len(deliveries),len(positive),
                       event_rows,len(event_roles),ticks,events is not None)
