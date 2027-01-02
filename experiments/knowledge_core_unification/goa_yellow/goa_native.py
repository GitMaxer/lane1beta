"""Detached, one-shot GOA -> native 64D geometry handoff.

This is a view of already-owned geometry, NOT a knowledge bank, graph proof
checker, neural projection, or physical affordance. A local HKB/RACR owner
must supply current fact/proof/geometry resolvers, including explicit identity
binding to native page/role addresses. Digests make audit rows comparable;
they do not authenticate a remote/caller-supplied resolver.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import struct
from typing import Protocol

MAX_STEPS = 32
MAX_LANES = 64
MAX_NATIVE_PREFLIGHT_CAPACITY = 4096
LANE_BYTES = 64 * 4
MAX_INT = (1 << 53) - 1
VERIFIED = frozenset(("fact", "derived"))
STATUSES = VERIFIED | {"hypothesis", "refused", "refusal", "unknown", "budget_exhausted"}


def bounded_native_capacity(bank,limit=MAX_NATIVE_PREFLIGHT_CAPACITY,*,expected=None):
    """Cheap conservative stock preflight work bound. Stock public pages
    materializes/sorts the FULL inventory for each lookup; capacity bounds
    that inventory under stock acquire/restore invariants. No page enumeration
    here, no bank mutation, no claim of metered CPU/native physical work.
    """
    if type(limit) is not int or not 1<=limit<=MAX_NATIVE_PREFLIGHT_CAPACITY:
        raise ValueError('bounded native preflight capacity limit required')
    capacity=bank.capacity
    if type(capacity) is not int or not 1<=capacity<=limit or (expected is not None and capacity!=expected):
        raise ValueError('native bank capacity exceeds or changed preflight work cap')
    return capacity


@dataclass(frozen=True, slots=True)
class NativeInventoryQuote:
    """Upper bound for stock pages tuple materialization in ONE preflight
    pass, for the current independently audited stock call graph only.
    Excludes external callbacks, CPU sort/hash/geometry cost, and physical work.
    """
    adapter: str
    leaves: int
    roles_per_leaf: int
    selected_receipts: int
    bank_capacity: int
    pages_getter_calls_upper: int
    page_references_upper: int


def quote_native_inventory(adapter, leaves, selected_receipts, capacity, *, max_page_references=None):
    """Bound exact three-role plans without enumerating the bank.
    For pinned stock, validate=R lookups and plan_role_read<=4R:
    initial/final validate plus per-role page and field. R=3.
    Nested 1+R+4R+R=19 per leaf; external 1+selected receipt;
    recursive 2+R+4R+R=20+selected receipt. Stock getter sorts/materializes
    every page, <= declared capacity under stock acquire/restore invariants.
    """
    if (type(leaves) is not int or not 1<=leaves<=MAX_LANES//3 or
            type(selected_receipts) is not int or not 0<=selected_receipts<=leaves or
            type(capacity) is not int or not 1<=capacity<=MAX_NATIVE_PREFLIGHT_CAPACITY or
            (max_page_references is not None and
             (type(max_page_references) is not int or not 0<=max_page_references<=MAX_INT))):
        raise ValueError('bounded native inventory quote shape or cap required')
    if adapter=='nested':
        if selected_receipts:raise ValueError('external association callback work excluded from nested quote')
        calls=leaves*19
    elif adapter=='external_association':calls=leaves+selected_receipts
    elif adapter=='recursive_association':calls=leaves*20+selected_receipts
    else:raise ValueError('unknown pinned native inventory quote adapter')
    quote=NativeInventoryQuote(adapter,leaves,3,selected_receipts,capacity,calls,calls*capacity)
    if max_page_references is not None and quote.page_references_upper>max_page_references:
        raise ValueError('native page-reference materialization quote exceeds caller cap')
    return quote


def _name(x: str) -> str:
    if type(x) is not str or not x.strip() or '\x00' in x or len(x.encode()) > 256:
        raise ValueError("bounded opaque identity required")
    return x


def _int(x: int) -> int:
    if type(x) is not int or not 0 <= x <= MAX_INT:
        raise ValueError("nonnegative safe integer required")
    return x


def _unit_scalar(x: float) -> float:
    if type(x) not in (int, float) or not 0 <= x <= 1 or not math.isfinite(x):
        raise ValueError("bounded finite real required")
    return float(x)


def _sha(x: str) -> str:
    if type(x) is not str or len(x) != 64 or any(c not in "0123456789abcdef" for c in x):
        raise ValueError("SHA-256 required")
    return x


def _json_sha(x) -> str:
    return sha256(json.dumps(x, sort_keys=True, ensure_ascii=False,
                             allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def cue_bytes(cue) -> bytes:
    """Preserve the 64 coordinates in order, including signed zeros.

    This is the existing bounded HMCE *input* interface; does not encode/twist
    a vector or collapse it to the native output lane. The original signed cue
    is kept separately from role-addressed output geometry.
    """
    if type(cue) not in (list, tuple) or len(cue) != 64 or any(
        type(v) not in (int, float) or not -1 <= v <= 1 or not math.isfinite(v) for v in cue
    ):
        raise ValueError("finite bounded 64D cue required")
    return struct.pack("<64d", *cue)



@dataclass(frozen=True, slots=True)
class CanonicalStockCue:
    """Existing stock 64D bytes and lossless GOA input, not a source proof."""
    coordinates: tuple[float, ...]
    stock_bytes: bytes   # exact concatenated canonical float32 role fields
    input64: bytes       # existing GOA <64d representation, value exact
    fingerprint: str

    @property
    def identity_verified(self):return False
    @property
    def source_association_permitted(self):return False
    @property
    def execution_permitted(self):return False


def canonical_stock_cue(code, *, expected_fingerprint: str) -> CanonicalStockCue:
    """Copy the existing stock HarmonicCode role fields verbatim as a GOA cue.

    No raw-cue normalization, no reconstruction or new geometry. The caller
    provides the expected actual stock carrier fingerprint; content equality
    alone does not establish a current owner, Page, Event or HKB source join.
    Only the existing 64D fields are read, never the bank or physiology.
    """
    import numpy as np
    from ziwago.memory.native_knowledge_core import HarmonicCode,Layout
    expected=_sha(expected_fingerprint)
    if type(code) is not HarmonicCode or type(code.layout) is not Layout:
        raise ValueError('exact existing stock HarmonicCode required')
    sizes=code.layout.roles
    if (type(sizes) is not tuple or len(sizes)!=3 or
            any(type(n) is not int or n<2 or n%2 for n in sizes) or sum(sizes)!=64 or
            code.layout.width not in (256,512) or type(code.fields) is not tuple or len(code.fields)!=3):
        raise ValueError('canonical stock three-role 64D layout required')
    parts=[]
    for field,n in zip(code.fields,sizes,strict=True):
        # The stock constructor always freezes finite little-endian float32
        # unit fields. Validate their shape/format/invariant; never rescale.
        if (type(field) is not np.ndarray or field.shape!=(n,) or field.dtype!=np.dtype('<f4') or
                field.flags.writeable or not np.isfinite(field).all() or
                abs(float(np.linalg.norm(field))-1.)>3e-6):
            raise ValueError('invalid canonical stock role field')
        parts.append(field.tobytes(order='C'))
    raw=b''.join(parts)
    if len(raw)!=256 or sha256(raw).hexdigest()!=expected or code.fingerprint!=expected:
        raise ValueError('stock carrier fingerprint mismatch')
    coordinates=struct.unpack('<64f',raw)
    packed=cue_bytes(coordinates)
    if struct.pack('<64f',*coordinates)!=raw:
        raise ValueError('stock carrier roundtrip differs')
    return CanonicalStockCue(coordinates,raw,packed,expected)


def _validate_cue(value):
    if type(value) is not bytes or len(value) != 512:
        raise ValueError("canonical 64D cue bytes required")
    if cue_bytes(struct.unpack("<64d", value)) != value:
        raise ValueError("malformed 64D cue")


def _validate_lane(value):
    if type(value) is not bytes or len(value) != LANE_BYTES:
        raise ValueError("64D little-endian float32 lane required")
    x = struct.unpack("<64f", value)
    if any(not math.isfinite(v) for v in x) or not any(v != 0 for v in x):
        raise ValueError("finite nonzero native lane required")


@dataclass(frozen=True, slots=True)
class SnapshotPin:
    owner: str
    generation: str
    context: str
    scope_version: str

    def __post_init__(self):
        for v in (self.owner, self.generation, self.context):
            _name(v)
        if self.scope_version != "":
            _name(self.scope_version)
        elif type(self.scope_version) is not str:
            raise ValueError("scope version must be text")

    @classmethod
    def from_view(cls, view):
        return cls(view.owner, view.generation, view.context, view.scope_version)


@dataclass(frozen=True, slots=True)
class FactPin:
    id: str
    subject: str
    predicate: str
    object: str
    context: str
    source: str
    version: str
    polarity: int
    status: str
    functional: bool
    scope_version: str

    def __post_init__(self):
        for v in (self.id, self.subject, self.predicate, self.object, self.context,
                  self.source, self.version, self.status, self.scope_version):
            _name(v)
        if type(self.polarity) is not int or self.polarity not in (-1, 1) or type(self.functional) is not bool:
            raise ValueError("typed observed polarity/functionality required")

    @classmethod
    def from_edge(cls, edge):
        return cls(edge.id, edge.subject, edge.predicate, edge.object,
                   edge.context, edge.source, edge.version, edge.polarity,
                   edge.status, edge.functional, edge.scope_version)

    @property
    def key(self):
        return (self.id, self.subject, self.predicate, self.object, self.context,
                self.source, self.version, self.polarity, self.status, self.functional,
                self.scope_version)


@dataclass(frozen=True, slots=True)
class Request:
    snapshot: SnapshotPin
    input64: bytes
    operator: str
    status: str
    uncertainty: float
    support: tuple[FactPin, ...]
    proof_key: str
    guards: tuple[FactPin, ...] = ()
    reason: str = ""
    trace_key: str = ""

    def __post_init__(self):
        if type(self.snapshot) is not SnapshotPin:
            raise ValueError("current owner snapshot required")
        _validate_cue(self.input64)
        _name(self.operator)
        if type(self.status) is not str or self.status not in STATUSES:
            raise ValueError("typed result status required")
        _unit_scalar(self.uncertainty)
        if (type(self.support) is not tuple or type(self.guards) is not tuple or
                len(self.support) + len(self.guards) > MAX_STEPS or
                any(type(x) is not FactPin for x in self.support + self.guards)):
            raise ValueError("bounded ordered fact pins required")
        if (len(set(f.id for f in self.support)) != len(self.support) or
                len(set(f.id for f in self.guards)) != len(self.guards)):
            raise ValueError("duplicate evidence in ordered route")
        if any(f.status != "observation" or f.context != self.snapshot.context or
               f.version != self.snapshot.generation or
               f.scope_version != self.snapshot.scope_version for f in self.support + self.guards):
            raise ValueError("foreign/stale/non-observation fact support")
        if self.status == "fact" and (not self.support or len({
                (f.subject, f.predicate, f.object) for f in self.support
        }) != 1):
            raise ValueError("fact result requires one logical assertion")
        if self.status == "derived" and not self.support:
            raise ValueError("derived result requires witnessed proof support")
        if self.status in VERIFIED:
            _sha(self.proof_key)
            if not self.snapshot.scope_version:
                raise ValueError("verified results require a current observed scope")
            if any(f.polarity != 1 for f in self.support + self.guards):
                raise ValueError("negative observations not a positive geometric route")
        elif self.proof_key != "":
            raise ValueError("nonverified result may not claim a proof key")
        if self.reason != "":
            _name(self.reason)
        if self.trace_key != "":
            _sha(self.trace_key)

    @property
    def key(self):
        s = self.snapshot
        return (s.owner, s.generation, s.context, s.scope_version, self.input64.hex(),
                self.operator, self.status, self.uncertainty,
                [f.key for f in self.support], self.proof_key,
                [f.key for f in self.guards], self.reason, self.trace_key)

    @property
    def fingerprint(self):
        return _json_sha(("goa.readout.request.v1", self.key))


@dataclass(frozen=True, slots=True)
class ObservedLane:
    """Read-only literal output; no synthetic answer vector or dose allocation."""
    fact: FactPin
    page_key: str
    page_revision: int
    page_sha: str
    page_event: str
    zone: int
    kind: str
    tile: int
    weight: float
    values64: bytes

    def __post_init__(self):
        if (type(self.fact) is not FactPin or self.fact.status != "observation" or
                self.fact.polarity != 1):
            raise ValueError("positive observed fact identity required")
        for v in (self.page_key, self.page_event, self.kind):
            _name(v)
        if self.page_key in ("source", "observed_source") or self.kind == "collapsed":
            raise ValueError("fallback/collapsed geometry is not bound factual evidence")
        _sha(self.page_sha)
        for v in (self.page_revision, self.zone, self.tile):
            _int(v)
        _unit_scalar(self.weight)
        _validate_lane(self.values64)

    @property
    def geometry_sha(self):
        return sha256(self.values64).hexdigest()

    @property
    def key(self):
        return (self.fact.key, self.page_key, self.page_revision, self.page_sha,
                self.page_event, self.zone, self.kind, self.tile, self.weight,
                self.values64.hex())


class OwnerRead(Protocol):
    """Trusted, local authority; not a remotely supplied serialized payload.

    The verifier must independently check the full proof semantics/current
    contradiction/absence status for this query, not merely a hash. `lanes`
    needs an owner-certified identity binding to current native geometry.
    Unbound/ambiguous facts must return no lanes. No callbacks may write HKB.
    """
    def snapshot(self) -> SnapshotPin: ...
    def fact(self, identity: str) -> FactPin | None: ...
    def verify_proof(self, request: Request) -> bool: ...
    def lanes(self, fact: FactPin) -> tuple[ObservedLane, ...]: ...


@dataclass(frozen=True, slots=True)
class GeometryResult:
    request: Request
    lanes: tuple[ObservedLane, ...]
    read_calls: int
    seal: str

    @property
    def nbytes(self):
        return len(self.lanes) * LANE_BYTES

    @property
    def execution_permitted(self):
        # Never a native physical/learning capability. RACR owns scheduling,
        # energy/dose, actual event capture and subsequent admission.
        return False


@dataclass(frozen=True, slots=True)
class NativePlanEntry:
    """Stock Lane plus the exact source/proof/role/zone pin it cannot carry."""
    pin: ObservedLane
    lane: object  # ziwago.memory.native_knowledge_port.Lane (imported lazily)


@dataclass(frozen=True, slots=True)
class NativeReadPlan:
    request: Request
    entries: tuple[NativePlanEntry, ...]
    seal: str
    issue_calls: int
    revalidation_calls: int

    @property
    def execution_permitted(self):
        return False


class Readout:
    """Single outstanding result lease; consume re-resolves all live evidence.

    Retains only the bounded ordered result (not owner graph or memory).
    Costs are actual callback counts and literal lane bytes, not estimates of
    callback internals or physiological energy. This class never calls tick,
    learning, HKB write, geometry generation or any native afferent hook.
    """
    def __init__(self, owner: OwnerRead, *, max_steps=MAX_STEPS, max_lanes=MAX_LANES,
                 max_bytes=MAX_LANES * LANE_BYTES):
        for x in (max_steps, max_lanes, max_bytes):
            _int(x)
        if not (1 <= max_steps <= MAX_STEPS and 1 <= max_lanes <= MAX_LANES and
                LANE_BYTES <= max_bytes <= MAX_LANES * LANE_BYTES):
            raise ValueError("invalid handoff bounds")
        self._owner = owner
        self._max_steps, self._max_lanes, self._max_bytes = max_steps, max_lanes, max_bytes
        self._issued = None
        self._issued_seal = None

    def _resolve(self, request: Request):
        if type(request) is not Request or len(request.support) + len(request.guards) > self._max_steps:
            raise ValueError("bounded typed request required")
        count = 0
        def invoke(callback, *args):
            nonlocal count
            count += 1
            return callback(*args)
        def guard():
            resolved = invoke(self._owner.snapshot)
            if type(resolved) is not SnapshotPin or resolved != request.snapshot:
                raise ValueError("foreign/stale owner generation/scope")
        guard()
        for expected in request.support + request.guards:
            actual = invoke(self._owner.fact, expected.id)
            if type(actual) is not FactPin or actual != expected:
                raise ValueError("stale/mismatched fact/source/role")
        # Do not let hypotheses/refusals request geometry or claim a verified
        # proof even when all their partial support rows are current.
        result = []
        if request.status in VERIFIED:
            if invoke(self._owner.verify_proof, request) is not True:
                raise ValueError("unverified/conflicting proof")
            seen = set()
            for fact in request.support:
                group = invoke(self._owner.lanes, fact)
                if type(group) is not tuple or not group:
                    raise ValueError("no current owner-certified geometry binding")
                n = len(result) + len(group)
                if n > self._max_lanes or n * LANE_BYTES > self._max_bytes:
                    raise ValueError("geometry budget exceeded")
                for lane in group:
                    if type(lane) is not ObservedLane or lane.fact != fact:
                        raise ValueError("foreign geometry/fact association")
                    # Even distinct source IDs cannot count a single physical
                    # page lane twice as independent corroboration.
                    identity = (lane.page_key, lane.zone, lane.kind, lane.tile)
                    if identity in seen:
                        raise ValueError("duplicate physical lane")
                    seen.add(identity)
                    result.append(lane)
        guard()
        return tuple(result), count

    def issue(self, request: Request) -> GeometryResult:
        if self._issued is not None:
            raise ValueError("outstanding geometry lease")
        lanes, count = self._resolve(request)
        seal = _json_sha(("goa.readout.v1", request.key,
                          [lane.key for lane in lanes], count))
        self._issued = GeometryResult(request, lanes, count, seal)
        self._issued_seal = seal
        return self._issued

    def consume(self, result: GeometryResult) -> GeometryResult:
        """One-shot current read plan. Replay/failed revalidation consumes lease.

        An identical cloned or re-sealed object is still not this live lease.
        """
        issued = self._issued
        issued_seal = self._issued_seal
        self._issued = self._issued_seal = None
        if issued is None or result is not issued:
            raise ValueError("absent/foreign/replayed geometry lease")
        lanes, count = self._resolve(result.request)
        expected = _json_sha(("goa.readout.v1", result.request.key,
                              [lane.key for lane in lanes], count))
        if count != result.read_calls or lanes != result.lanes or expected != result.seal or expected != issued_seal:
            raise ValueError("geometry changed or lease tampered")
        return result

    def consume_native(self, result: GeometryResult) -> NativeReadPlan:
        """Resolve stock Lane descriptors without dropping their graph pins.

        Local RACR may inspect this detached plan. Only its own current
        session and physical checks can authorize actual scheduled delivery;
        this does not change Window, inject a lane, or advance chemistry.
        """
        import numpy as np
        from ziwago.memory.native_knowledge_port import Lane
        current = self.consume(result)
        entries = []
        for pin in current.lanes:
            lane = Lane(pin.page_key, pin.kind, pin.tile,
                        np.frombuffer(pin.values64, dtype="<f4"), pin.weight)
            if (lane.record, lane.kind, lane.index, lane.weight,
                    lane.values.astype("<f4", copy=False).tobytes()) != (
                    pin.page_key, pin.kind, pin.tile, pin.weight, pin.values64):
                raise ValueError("native Lane constructor changed bound geometry")
            entries.append(NativePlanEntry(pin, lane))
        return NativeReadPlan(current.request, tuple(entries), current.seal,
                              current.read_calls, current.read_calls)

    def close(self):
        self._issued = self._issued_seal = None


@dataclass(frozen=True, slots=True)
class NativeBinding:
    """Explicit HKB owner-certified reference to an actual native Page.

    IDs must not be inferred from cosine proximity, lexical labels, or a GOA
    proof. An upstream owner must establish and return this identity binding.
    `tiles` is the ordered role/pair lane address list selected by that owner;
    it may never contain `collapsed` or fallback/source pseudo-records.
    """
    fact: FactPin
    page_key: str
    page_revision: int
    page_sha: str
    page_event: str
    zone: int
    tiles: tuple[tuple[str, int], ...]
    weight: float

    def __post_init__(self):
        if type(self.fact) is not FactPin or self.fact.status != "observation":
            raise ValueError("observed fact binding required")
        _name(self.page_key)
        _name(self.page_event)
        _sha(self.page_sha)
        for v in (self.page_revision, self.zone):
            _int(v)
        _unit_scalar(self.weight)
        if self.page_key in ("source", "observed_source"):
            raise ValueError("source fallback is not fact geometry")
        if (type(self.tiles) is not tuple or not 1 <= len(self.tiles) <= MAX_LANES or
                any(type(x) is not tuple or len(x) != 2 for x in self.tiles)):
            raise ValueError("bounded ordered native lane addresses required")
        for kind, tile in self.tiles:
            _name(kind)
            _int(tile)
            if kind == "collapsed":
                raise ValueError("collapsed lanes do not preserve role identity")
        if len(set(self.tiles)) != len(self.tiles):
            raise ValueError("duplicate native lane address")


def native_page_geometry(binding: NativeBinding, page) -> tuple[ObservedLane, ...]:
    """Use the *existing* native port's lane construction verbatim.

    Caller must resolve `binding` and `page` from the same authorized local
    current owner (outside this function). The exact page pin and lane
    addresses are checked here, but this function cannot establish that
    identity association or authenticate event occurrence. No session hook
    called and no physical work. This is compatible geometry, not delivery.
    """
    from ziwago.memory.native_knowledge_core import Page
    from ziwago.memory.native_knowledge_port import lanes
    if type(binding) is not NativeBinding or type(page) is not Page:
        raise ValueError("current native page and typed binding required")
    page_sha = page.fingerprint
    if (page.key, page.revision, page_sha, page.event, page.zone) != (
        binding.page_key, binding.page_revision, binding.page_sha,
        binding.page_event, binding.zone
    ):
        raise ValueError("stale/foreign native page binding")
    available = {(lane.kind, lane.index): lane for lane in
                 lanes(page.layout, page.payload, page.key, binding.weight)}
    result = []
    for key in binding.tiles:
        lane = available.get(key)
        if lane is None or lane.record != binding.page_key:
            raise ValueError("owner-requested role lane absent")
        values = lane.values.astype('<f4', copy=False).tobytes()
        result.append(ObservedLane(binding.fact, page.key, page.revision,
                                   page_sha, page.event, page.zone,
                                   lane.kind, lane.index, lane.weight, values))
    return tuple(result)
