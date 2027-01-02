"""Read-only paused-owner chemistry receipt for GOA's logical work cap.

ATP and ADO are *separate* current stock physiology pools. The cap is a
conservative Q8 product in declared GOA accounting units, not an ATP cost
model, neural actuator, proof feature, or claim that a physical event took
place. No runtime hook, phase/learning change, command, or HKB write.
"""
from dataclasses import dataclass, fields, is_dataclass
from hashlib import sha256
import json
import math

from .adaptive_routing import resource_cap
from .cognitive_menu import RelationIntent, GraphIntent, dispatch
from .extraction import NavigationBatch
from .navigation_read import NavigationIntent, NavigationRead
from .goa_native import SnapshotPin, _name, _sha

MAX_ZONES=32
MAX_INT=(1<<53)-1
STOCK_ORIGIN="live_stock_chemistry_read"
FIXTURE_ORIGIN="detached_fixture"


def _int(x):
    if type(x) is not int or not 0<=x<=MAX_INT:
        raise ValueError("nonnegative safe integer required")
    return x


def _finite(x, *, fraction=False):
    if type(x) not in (float,int) or x<0 or (fraction and x>1):
        raise ValueError("finite nonnegative/resource fraction required")
    try:value=float(x)
    except OverflowError as exc:raise ValueError("finite resource scalar required") from exc
    if not math.isfinite(value):raise ValueError("finite resource scalar required")
    return value


def _hash(x):
    return sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,
                allow_nan=False,separators=(",",":")).encode()).hexdigest()


def intent_fingerprint(intent, navigation=None):
    """Pin bounded query/laws/navigation values, never the owner's full Map.

    This is metadata identity, not proof validation or global geometry.
    Require an explicit existing bounded navigation batch, not a generator.
    """
    if type(intent) not in (RelationIntent,GraphIntent,NavigationIntent):
        raise ValueError("explicit GOA intent required")
    if type(intent) is RelationIntent:
        if navigation is not None:raise ValueError("relation identity is not navigation")
    else:
        q=intent.request
        if q.cue:
            if (type(navigation) is not NavigationBatch or type(navigation.candidates) is not tuple or
                len(navigation.candidates)>256 or
                (navigation.owner,navigation.generation,navigation.context)!=(q.owner,q.generation,q.context)):
                raise ValueError("bounded current navigation batch required")
            if not q.active_zones:
                raise ValueError("explicit active zones required for navigation resource binding")
        elif navigation is not None:
            raise ValueError("direct graph route does not use navigation")
    visited=0
    def canon(x,depth=0):
        nonlocal visited
        visited+=1
        if visited>32768 or depth>10:
            raise ValueError("bounded intent metadata required")
        if x is None or type(x) is bool:return x
        if type(x) is str:
            if "\x00" in x or len(x.encode())>256:raise ValueError("bounded intent text required")
            return x
        if type(x) is int:
            if not -MAX_INT<=x<=MAX_INT:raise ValueError("bounded intent integer required")
            return x
        if type(x) is float:
            if not math.isfinite(x):raise ValueError("finite intent geometry required")
            return x
        if type(x) in (tuple,list):
            if len(x)>256:raise ValueError("bounded intent sequence required")
            return (type(x).__name__,tuple(canon(v,depth+1) for v in x))
        if is_dataclass(x) and not isinstance(x,type):
            fs=fields(x)
            if len(fs)>32:raise ValueError("bounded typed intent metadata required")
            return (type(x).__module__,type(x).__qualname__,tuple((f.name,canon(getattr(x,f.name),depth+1)) for f in fs))
        raise ValueError("unsupported intent metadata")
    return _hash(("goa.resource.intent.v1",canon(intent),canon(navigation)))


@dataclass(frozen=True, slots=True)
class ResourceRequest:
    snapshot: SnapshotPin
    source_pin: str
    intent_pin: str
    zones: tuple[int,...]

    def __post_init__(self):
        if type(self.snapshot) is not SnapshotPin:raise ValueError("owner generation pin required")
        _sha(self.source_pin);_sha(self.intent_pin)
        if (type(self.zones) is not tuple or not 1<=len(self.zones)<=MAX_ZONES or
            any(type(z) is not int or not 0<=z<=MAX_INT for z in self.zones) or
            len(set(self.zones))!=len(self.zones)):
            raise ValueError("explicit distinct bounded native zone ids required")

    @property
    def key(self):
        s=self.snapshot
        return (s.owner,s.generation,s.context,s.scope_version,self.source_pin,self.intent_pin,self.zones)


def bind_resource_request(intent, *,snapshot:SnapshotPin,source_pin:str,zones:tuple[int,...],navigation=None):
    if type(snapshot) is not SnapshotPin:raise ValueError("owner generation pin required")
    if type(intent) is RelationIntent:
        identity=(intent.owner,intent.generation,intent.context)
    elif type(intent) in (GraphIntent,NavigationIntent):
        q=intent.request;identity=(q.owner,q.generation,q.context)
        if (q.cue and (not q.active_zones or q.active_zones!=zones)) or (q.active_zones and q.active_zones!=zones):
            raise ValueError("native resource zones differ from explicit graph/navigation zones")
        if q.expected_scope_version is not None and q.expected_scope_version!=snapshot.scope_version:
            raise ValueError("foreign/stale navigation scope version")
    else:raise ValueError("explicit GOA intent required")
    if type(snapshot) is not SnapshotPin or identity!=(snapshot.owner,snapshot.generation,snapshot.context):
        raise ValueError("foreign resource intent/snapshot")
    return ResourceRequest(snapshot,source_pin,intent_fingerprint(intent,navigation),zones)


@dataclass(frozen=True, slots=True)
class ZonalObservation:
    origin: str
    tick: int
    cortex_tick: int
    time_ms: float
    phase: str
    zone_count: int
    zones: tuple[int,...]
    atp: tuple[float,...]
    ado: tuple[float,...]

    def __post_init__(self):
        if type(self.origin) is not str or self.origin not in (STOCK_ORIGIN,FIXTURE_ORIGIN):raise ValueError("current or explicit fixture origin required")
        if _int(self.tick)!=_int(self.cortex_tick):raise ValueError("chemistry/owner clock mismatch")
        _finite(self.time_ms)
        if type(self.phase) is not str or self.phase not in ("awake","nrem","rem"):raise ValueError("invalid observed phase")
        if not _int(self.zone_count):raise ValueError("positive native zone count required")
        if (type(self.zones) is not tuple or not 1<=len(self.zones)<=MAX_ZONES or
            any(type(z) is not int or not 0<=z<self.zone_count for z in self.zones) or
            len(set(self.zones))!=len(self.zones)):
            raise ValueError("observed explicit zone ids required")
        for vector in (self.atp,self.ado):
            if type(vector) is not tuple or len(vector)!=len(self.zones):raise ValueError("native resource vector width")
            for x in vector:_finite(x,fraction=True)

    @property
    def energy(self):
        # Stock NKB availability. Kept only as diagnostic, never chemistry
        # recovered from an energy-only row or proof evidence feature.
        return tuple(a*(1.-d) for a,d in zip(self.atp,self.ado,strict=True))

    @property
    def key(self):
        return (self.origin,self.tick,self.cortex_tick,self.time_ms,self.phase,
                self.zone_count,self.zones,self.atp,self.ado)


class StockChemistryReader:
    """Actual stock paused OrganismPhysiology read, not a telemetry restore.

    Uses explicit state-neutral admission methods already in the runtime.
    The enclosing local session must own exclusive clock/owner access and
    establish HKB/source association. Python values cannot authenticate a
    foreign caller or prove the occurrence of a physical tick.
    """
    def __init__(self,owner):
        from ziwago.organism.physiology import OrganismPhysiology
        if type(owner.chemistry) is not OrganismPhysiology:
            raise ValueError("actual stock OrganismPhysiology required")
        self._owner=owner;self._chem=owner.chemistry;self._cortex=owner.moe_cortex
        if self._chem.n_zones!=self._cortex.n_columns:
            raise ValueError("native owner zone topology mismatch")

    def read(self,request:ResourceRequest):
        c=self._chem;n=self._cortex;owner=self._owner
        def clock():
            if owner.chemistry is not c or owner.moe_cortex is not n or c.n_zones!=n.n_columns:
                raise ValueError("foreign/replaced chemistry or cortex owner")
            return (_int(c.tick),_int(n.global_clock_tick),_finite(c.time_ms),c.phase,c.is_awake,_int(c.n_zones))
        before=clock()
        if before[0]!=before[1] or type(before[4]) is not bool or before[4]!=(before[3]=="awake"):
            raise ValueError("native shared clock/phase not current")
        if any(z>=before[5] for z in request.zones):raise ValueError("native zone out of range")
        c._validate_live_scalar_state()  # native, read-only admission
        a=c._validated_fraction_pool("zone_atp");d=c._validated_fraction_pool("zone_ado")
        def read_selected(pool):return tuple(float(pool[z]) for z in request.zones)
        atp,ado=read_selected(a),read_selected(d)
        if (clock()!=before or c.zone_atp is not a or c.zone_ado is not d or
            atp!=read_selected(a) or ado!=read_selected(d) or clock()!=before or
            c.zone_atp is not a or c.zone_ado is not d):
            raise ValueError("chemistry owner moved during read-only capture")
        return ZonalObservation(STOCK_ORIGIN,before[0],before[1],before[2],before[3],
                                before[5],request.zones,atp,ado)


@dataclass(frozen=True, slots=True)
class ResourceTicket:
    request: ResourceRequest
    observation: ZonalObservation
    seal: str

    @property
    def execution_permitted(self):return False


@dataclass(frozen=True, slots=True)
class ResourceQuota:
    request: ResourceRequest
    origin: str
    receipt_sha: str
    base_budget: int
    effective_budget: int
    atp_q8: tuple[int,...]
    ado_q8: tuple[int,...]
    zone_caps: tuple[int,...]

    @property
    def execution_permitted(self):return False


class ResourceLease:
    """Live single-use local resource cap; no authority by serialized digest.

    `current_snapshot` and `qualify_owner(request, owner)` are the mandatory
    local current HKB/source/intent/zone-to-native-owner join. It is not
    available from similarity or a historical energy product. The holder
    must keep the actual owner paused, even across a detached GOA read.
    """
    def __init__(self,owner,*,current_snapshot,qualify_owner):
        reader=StockChemistryReader(owner)
        self._setup(owner,reader.read,STOCK_ORIGIN,current_snapshot,qualify_owner)

    @classmethod
    def detached_fixture(cls,owner,*,reader,current_snapshot,qualify_owner):
        """Only a labelled detached test fixture; never a live chemistry API."""
        x=object.__new__(cls);x._setup(owner,reader,FIXTURE_ORIGIN,current_snapshot,qualify_owner)
        return x

    def _setup(self,owner,reader,origin,current_snapshot,qualify_owner):
        if not callable(current_snapshot) or not callable(qualify_owner) or not callable(reader):
            raise ValueError("explicit local resource authority required")
        self._owner=owner;self._reader=reader;self._origin=origin
        self._snapshot=current_snapshot;self._join=qualify_owner
        self._issued=None;self._seal=None

    def _capture(self,request):
        if type(request) is not ResourceRequest:raise ValueError("typed resource request required")
        def guard():
            if self._snapshot()!=request.snapshot or self._join(request,self._owner) is not True:
                raise ValueError("foreign/stale HKB/source/native-owner resource association")
        guard();observed=self._reader(request);guard()
        if type(observed) is not ZonalObservation or observed.origin!=self._origin or observed.zones!=request.zones:
            raise ValueError("foreign/unqualified resource observation")
        return observed

    def issue(self,request):
        if self._issued is not None:raise ValueError("outstanding resource lease")
        observed=self._capture(request)
        self._seal=_hash(("goa.stock.resource.v1",request.key,observed.key))
        self._issued=ResourceTicket(request,observed,self._seal)
        return self._issued

    def consume(self,ticket,base_budget):
        original=self._issued;seal=self._seal;self.close()
        if original is None or ticket is not original:raise ValueError("foreign/replayed resource lease")
        base=_int(base_budget)
        observed=self._capture(ticket.request)
        new_seal=_hash(("goa.stock.resource.v1",ticket.request.key,observed.key))
        if observed!=ticket.observation or new_seal!=ticket.seal or new_seal!=seal:
            raise ValueError("resource clock/state changed or ticket tampered")
        # Floor ATP and ceil ADO before existing monotone integer resource
        # cap: never round up availability. Min across explicitly required
        # zones is the conservative joint-query bottleneck policy.
        aq=tuple(math.floor(256*a) for a in observed.atp)
        dq=tuple(math.ceil(256*d) for d in observed.ado)
        caps=tuple(resource_cap(base,atp_q8=a,ado_q8=d) for a,d in zip(aq,dq,strict=True))
        return ResourceQuota(ticket.request,observed.origin,seal,base,min(caps),aq,dq,caps)

    def verify_after(self,ticket,receipt_sha):
        # Not a second budget grant. Reject an intervening physical advance
        # or HKB/source move during a detached query before returning result.
        observed=self._capture(ticket.request)
        if observed!=ticket.observation or ticket.seal!=receipt_sha or _hash(("goa.stock.resource.v1",ticket.request.key,observed.key))!=receipt_sha:
            raise ValueError("owner resource state changed during detached query")

    def close(self):self._issued=self._seal=None


@dataclass(frozen=True, slots=True)
class ResourceDispatch:
    quota:ResourceQuota
    result:object
    @property
    def execution_permitted(self):return False


def dispatch_with_resource(world,intent,*,budget:int,lease:ResourceLease,ticket:ResourceTicket,
                           source_pin:str,navigation=None,hkb_binding=None,allow_fixture=False):
    """Current detached cognitive menu under pre-capped logical work budget.

    No chemistry enters proof/status/quality features. The ordinary HKB
    dispatch sees ONLY the effective integer cap; original cap and source
    receipt stay adjacent in ResourceDispatch. Fixture execution must be
    separately requested by tests. Raw archives/hints cannot act as leases.
    """
    if type(lease) is not ResourceLease or type(ticket) is not ResourceTicket:
        raise ValueError("live resource lease required")
    try:
        q=ticket.request;s=q.snapshot
        if (q!=bind_resource_request(intent,snapshot=s,source_pin=source_pin,zones=q.zones,navigation=navigation) or
            s.generation!=world.version or s.scope_version!=world.scope_versions.get(s.context,"")):
            raise ValueError("resource source/intent/current generation mismatch")
        if ticket.observation.origin!=STOCK_ORIGIN and allow_fixture is not True:
            raise ValueError("detached resource hint/fixture is not live native authority")
        quota=lease.consume(ticket,budget)
        result=dispatch(world,intent,budget=quota.effective_budget,navigation=navigation,hkb_binding=hkb_binding)
        if result.charged>quota.effective_budget or result.execution_permitted:
            raise ValueError("resource cap or detached result violated")
        allowed_navigation_status={"refused","unresolved","refused_or_unresolved","alternatives_incomplete",
            "ambiguous_or_unresolved","single_candidate_alternative","invariant_over_selected","ambiguous"}
        if type(intent) is NavigationIntent and (result.purpose!="navigation_alternatives" or
                result.status not in allowed_navigation_status or
                (result.result is not None and (type(result.result) is not NavigationRead or
                   result.result.identity_verified or result.result.execution_permitted or
                   any(a.identity_verified for a in result.result.alternatives)))):
            raise ValueError("navigation alternatives cannot establish identity or proof")
        lease.verify_after(ticket,quota.receipt_sha)
        return ResourceDispatch(quota,result)
    except BaseException:
        lease.close();raise


@dataclass(frozen=True, slots=True)
class ArchiveEnergy:
    """Energy-only historical diagnostic; no current cap or ATP/ADO recovery."""
    archive_sha:str
    tick:int
    zones:tuple[int,...]
    energy:tuple[float,...]

    def __post_init__(self):
        _sha(self.archive_sha);_int(self.tick)
        if type(self.zones) is not tuple or type(self.energy) is not tuple or len(self.zones)!=len(self.energy) or not self.zones or len(self.zones)>MAX_ZONES:
            raise ValueError("bounded archive energy fields required")
        if len(set(self.zones))!=len(self.zones):raise ValueError("duplicate archive zones")
        for z,e in zip(self.zones,self.energy,strict=True):_int(z);_finite(e,fraction=True)

    @property
    def origin(self):return "archive_energy_only"

    @property
    def execution_permitted(self):return False
