"""One-use, read-only fence for an externally authenticated owner cut.

No monotonic clock or HKB-to-Page association is invented here. A trusted
local producer must pin every Map/source/native-owner change (including ABA)
under an exclusive paused session. Equality of HKB content digests or stock
clock ticks is insufficient. Cooperating-process checks, not cryptographic
authentication; no execution, persistent epoch service or native mutation.
"""
from dataclasses import dataclass
from .goa_native import SnapshotPin, _sha
from .stock_role_transport import StockRoleMatch

MAX_INT = (1 << 53)-1
LIVE = 'external_live_owner_cut'
FIXTURE = 'detached_cut_fixture'


def _int(x):
    if type(x) is not int or not 0 <= x <= MAX_INT:
        raise ValueError('invalid owner cut/clock')
    return x


@dataclass(frozen=True, slots=True, eq=False)
class OwnerCut:
    origin: str
    authority: object  # producer identity, supplied independently
    clock: object      # physical-clock incarnation, *not* tick number
    world: object      # exact current immutable Map object, not its digest
    owner: object
    bank: object
    epoch: int         # external monotonic owner-wide cut; no local substitute
    tick: int
    cortex_tick: int
    snapshot: SnapshotPin
    request_pin: str
    source_receipt: str  # independent current source association receipt
    stock_seal: str      # exact already verified GOA readout seal
    activation_source: str
    lineage: str
    bank_revision: int
    context_epoch: int
    addresses: tuple   # (key, role, revision, page_sha, page_event)

    @property
    def execution_permitted(self): return False

    def same(self, other):
        if type(other) is not OwnerCut: return False
        if not all(getattr(self,k) is getattr(other,k) for k in ('authority','clock','world','owner','bank')):
            return False
        return self.key == other.key

    @property
    def key(self):
        return (self.origin,self.epoch,self.tick,self.cortex_tick,self.snapshot,
                self.request_pin,self.source_receipt,self.stock_seal,self.activation_source,self.lineage,
                self.bank_revision,self.context_epoch,self.addresses)


@dataclass(frozen=True, slots=True, eq=False)
class CutTicket:
    cut: OwnerCut
    match: StockRoleMatch
    @property
    def execution_permitted(self): return False


class LiveCutGuard:
    """Seal exactly one stock match at an owner cut and consume once.

    ``capture_current`` is installed only by the independent trusted owner
    service. It must return a fresh capture of the exact current Map object,
    monotonic epoch, clock incarnation, current source receipt and acquired
    stock address association. It is not a user-provided dict or an archive.
    Caller must hold the local owner's exclusive pause throughout each call;
    equality checks are not a lock or proof that a physical event occurred.
    Fixture acceptance is explicit and never promoted to a live cut.
    """
    def __init__(self, *, capture_current, authority, clock, owner, bank, view,
                 lease, allow_fixture=False):
        from ziwago.memory.native_knowledge_core import NativeKnowledgeCore
        from ziwago.memory.native_knowledge_coordinates import CoordinateView,CoordinateLease
        if (not callable(capture_current) or authority is None or clock is None or
                owner is None or type(bank) is not NativeKnowledgeCore or
                type(view) is not CoordinateView or type(lease) is not CoordinateLease or
                type(allow_fixture) is not bool):
            raise ValueError('independent source/clock owner and exact stock scope required')
        self._capture=capture_current;self._authority=authority;self._clock=clock
        self._owner=owner;self._bank=bank;self._view=view;self._lease=lease
        self._fixture=allow_fixture;self._issued=None;self._closed=False

    def _checked(self,match):
        cut=self._capture()
        if (type(cut) is not OwnerCut or cut.origin not in (LIVE,FIXTURE) or
                cut.authority is not self._authority or cut.clock is not self._clock or
                cut.owner is not self._owner or cut.bank is not self._bank or
                type(cut.snapshot) is not SnapshotPin or type(cut.addresses) is not tuple or
                not 1<=len(cut.addresses)<=3 or type(match) is not StockRoleMatch):
            raise ValueError('foreign or missing current external cut')
        if cut.origin==FIXTURE:
            if not self._fixture: raise ValueError('fixture cannot qualify a live handoff')
        else:
            from hkb.core import Map
            from ziwago.organism.physiology import OrganismPhysiology
            if type(cut.world) is not Map or type(self._owner.chemistry) is not OrganismPhysiology:
                raise ValueError('actual HKB and stock chemistry owners required')
        for n in (cut.epoch,cut.tick,cut.cortex_tick,cut.bank_revision,cut.context_epoch): _int(n)
        for h in (cut.request_pin,cut.source_receipt,cut.stock_seal,cut.activation_source):_sha(h)
        chemistry=self._owner.chemistry;cortex=self._owner.moe_cortex
        if (cut.tick!=cut.cortex_tick or cut.tick!=_int(chemistry.tick) or
                cut.cortex_tick!=_int(cortex.global_clock_tick) or
                cut.snapshot!=match.request.snapshot or cut.request_pin!=match.request.fingerprint or
                cut.stock_seal!=match.seal or
                cut.snapshot.generation!=cut.world.version or
                cut.snapshot.scope_version!=cut.world.scope_versions.get(cut.snapshot.context) or
                cut.bank_revision!=self._bank.revision or cut.bank_revision!=match.bank_revision or
                cut.lineage!=match.lineage or cut.context_epoch!=match.context_epoch):
            raise ValueError('owner cut clock/Map/source/bank revision mismatch')
        h=self._view.validate(self._lease,owner=self._owner,bank=self._bank)
        addresses=tuple((a.key,a.role,a.revision,a.page_sha,a.event) for a in self._lease.addresses)
        routes=tuple((a.page_key,a.kind,a.page_revision,a.page_sha,a.page_event) for a in match.routes)
        # Stock may expose multiple tiles per role. This guard only admits the
        # exact ordered, unambiguous three-role lease (not a graph scheduler).
        route_roles=tuple(dict.fromkeys(routes))
        if (cut.activation_source!=h.fingerprint or cut.activation_source!=match.source or
                cut.bank_revision!=self._lease.bank_revision or cut.lineage!=self._lease.lineage or
                cut.context_epoch!=self._lease.context_epoch or cut.addresses!=addresses or
                route_roles!=addresses or self._owner.chemistry is not chemistry or self._owner.moe_cortex is not cortex or
                chemistry.tick!=cut.tick or cortex.global_clock_tick!=cut.cortex_tick):
            raise ValueError('foreign/stale ordered stock source/address')
        return cut

    def _stable(self,match):
        a=self._checked(match);b=self._checked(match)
        if not a.same(b): raise ValueError('external owner cut moved during capture')
        return a

    def issue(self,match):
        if self._closed or self._issued is not None: raise ValueError('one-use owner cut guard')
        try: cut=self._stable(match)
        except Exception:
            self._closed=True;raise
        self._issued=CutTicket(cut,match)
        return self._issued

    def consume(self,ticket):
        # Burn on *any* consume attempt, including drift or foreign ticket.
        original=self._issued;self._issued=None
        if self._closed:raise ValueError('closed/replayed owner cut')
        self._closed=True
        if original is None or ticket is not original:raise ValueError('foreign owner cut ticket')
        if not original.cut.same(self._stable(original.match)):
            raise ValueError('owner cut changed or ABA; fresh admission required')
        return original.cut

    def close(self): self._closed=True;self._issued=None
