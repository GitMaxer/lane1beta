"""Bounded read-only extraction over HKB Ultimate's immutable Map API.

A navigation hint is not an evidence row. GOA never constructs a geometry,
stores a second fact base, infers a negative fact from an empty slot, or writes
to HKB. Only a bounded, version-pinned view of positive observations is emitted.
"""
from collections import deque
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import fsum, hypot, isfinite
import json


class StaleSnapshot(ValueError):
    """The requested owner/generation or local scope pin no longer matches."""


class NoncanonicalHKBComponent(ValueError):
    """Exposed actual local HKB subtype or mismatched canonical role key."""


def _local_component_types(world):
    """Actual Map local classes via its canonical lookup module globals.

    Used by legacy generic paths only when their world is the actual Map.
    Does not authenticate arbitrary Python runtime or admit a global index.
    Bound HKB callers independently pin code/world identity as before.
    """
    method=getattr(type(world),"lookup",None);gl=getattr(method,"__globals__",None)
    base=gl.get("Map") if isinstance(gl,dict) else None
    if isinstance(base,type) and isinstance(world,base):
        if type(world) is not base:
            raise NoncanonicalHKBComponent("nonexact_HKB_Map_type")
        role,fact=gl.get("Role"),gl.get("Fact")
        if type(role) is not type or type(fact) is not type:
            raise NoncanonicalHKBComponent("actual_HKB_component_types_unavailable")
        return role,fact
    return None,None  # existing duck-typed diagnostic adapters unchanged


def _require_role(role,predicate,role_type):
    if role is not None and role_type is not None:
        if type(role) is not role_type:
            raise NoncanonicalHKBComponent("nonexact_HKB_Role_type")
        if role.name!=predicate:
            raise NoncanonicalHKBComponent("noncanonical_HKB_Role_key")
    return role


class _ExactTypecheckSchema:
    """One bounded type gate per actual Map.check schema read."""
    def __init__(self,data,role_type):self.data,self.role_type=data,role_type
    def __getitem__(self,key):return _require_role(self.data[key],key,self.role_type)


class _ExactTypecheckView:
    def __init__(self,world,role_type):
        self.schema=_ExactTypecheckSchema(world.schema,role_type)
        self.entities=world.entities


def _checked_hkb_law(world,law,subject,role_type=None):
    """Run actual Map.check algorithm with exact local Role schema gate.

    Caller already pays original declared type-check reservation. No extra
    schema lookups; generic diagnostic adapters preserve their own check.
    """
    if role_type is None:role_type,_=_local_component_types(world)
    if role_type is None:return world.check(law,subject)
    return type(world).check(_ExactTypecheckView(world,role_type),law,subject)


def _name(value):
    return type(value) is str and bool(value.strip())


def _names(values):
    return type(values) is tuple and all(_name(x) for x in values)


def _vector(x):
    if (type(x) is not tuple or len(x) != 64 or
            any(type(v) not in (int, float) for v in x)):
        raise ValueError("navigation vectors must be numeric tuples of width 64")
    try:
        floats = tuple(float(v) for v in x)
    except OverflowError as exc:
        raise ValueError("nonfinite navigation vector") from exc
    norm = hypot(*floats)
    if not all(map(isfinite, floats)) or not isfinite(norm) or norm == 0:
        raise ValueError("navigation vector must have finite nonzero norm")
    return tuple(v / norm for v in floats)


@dataclass(frozen=True)
class EdgeRef:
    """Reference to one actual positive observation, not an asserted deduction."""
    id: str
    subject: str
    predicate: str
    object: str
    context: str
    source: str
    version: str
    polarity: int = 1
    status: str = "observation"
    functional: bool = True
    scope_version: str = ""


@dataclass(frozen=True)
class SlotEvidence:
    """Closure of one typed outgoing HKB slot (scope is on the view)."""
    subject: str
    predicate: str
    functional: bool
    status: str  # observed | missing | conflict | truncated
    edge_ids: tuple[str, ...]


@dataclass(frozen=True)
class NavigationSeed:
    """Externally provided Orange/owner navigation coordinates; never facts."""
    subject: str
    zone: int
    vector: tuple


@dataclass(frozen=True)
class NavigationBatch:
    owner: str
    generation: str
    context: str
    candidates: tuple[NavigationSeed, ...]
    # No tuple-wide inspection here; extraction reads only a budgeted prefix.


@dataclass(frozen=True)
class SeedHit:
    subject: str
    zone: int | None
    score: float | None


@dataclass(frozen=True)
class GraphRequest:
    owner: str
    generation: str
    context: str
    roles: tuple[str, ...]
    depth: int = 1
    # A direct typed seed avoids all navigation work; otherwise use cue+batch.
    subjects: tuple[str, ...] = ()
    cue: tuple = ()
    active_zones: tuple[int, ...] = ()
    min_score: float = -1.
    expected_scope_version: str | None = None
    domain_dispatch: bool = True  # False is the same indexed lookup control without role dispatch

    def __post_init__(self):
        if not all(map(_name, (self.owner, self.generation, self.context))):
            raise ValueError("owner, generation and context are required")
        if not _names(self.roles) or not self.roles or len(set(self.roles)) != len(self.roles):
            raise ValueError("explicit distinct directed roles are required")
        if type(self.depth) is not int or self.depth < 1:
            raise ValueError("depth must be a positive integer")
        if not _names(self.subjects) or len(set(self.subjects)) != len(self.subjects):
            raise ValueError("direct subjects must be distinct names")
        if (type(self.active_zones) is not tuple or
                any(type(z) is not int or z < 0 for z in self.active_zones) or
                len(set(self.active_zones)) != len(self.active_zones)):
            raise ValueError("active zones must be distinct nonnegative integers")
        if bool(self.subjects) == bool(self.cue):
            raise ValueError("provide either direct subjects or a 64D cue")
        if self.subjects and self.active_zones:
            raise ValueError("zone-restricted queries require navigation candidates")
        if self.cue:
            _vector(self.cue)
        if (type(self.min_score) not in (int, float) or
                not -1. <= self.min_score <= 1.):
            raise ValueError("min_score must be in [-1, 1]")
        if type(self.domain_dispatch) is not bool:
            raise ValueError("domain_dispatch must be bool")
        if (self.expected_scope_version is not None and
                type(self.expected_scope_version) is not str):
            raise ValueError("scope version must be text")


@dataclass(frozen=True)
class ExtractionBudget:
    """Explicit work and output caps; none are silently relaxed.

    Pooled work uses logical operation units, not FLOPs, time or physical
    energy. One unit per schema read, role check, dispatch entry, seed/candidate
    read, indexed lookup, row inspection or selected-rank comparison;
    64 units per attempted 64D normalization/score. Verification additionally
    charges each supplied edge/slot validation. Output bookkeeping and small
    shape/pin validation are bounded by the other caps, not timed here.
    """
    max_candidates: int = 128
    max_seeds: int = 8
    max_roles: int = 16
    max_role_checks: int = 256
    max_lookups: int = 128
    max_rows: int = 512
    max_edges: int = 256
    max_nodes: int = 128
    max_work_units: int = 2**63 - 1  # pooled logical-work budget

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in vars(self).values()):
            raise ValueError("all budgets must be nonnegative integers")


@dataclass(frozen=True)
class ExtractionCost:
    candidate_reads: int = 0
    role_checks: int = 0
    schema_reads: int = 0
    lookups: int = 0
    rows_inspected: int = 0
    rows_skipped_before_inspection: int = 0
    accepted_edges: int = 0
    accepted_nodes: int = 0
    seed_checks: int = 0
    dispatch_entries: int = 0
    vector_coordinates: int = 0
    ranking_checks: int = 0

    @property
    def work_units(self):
        return (self.candidate_reads + self.role_checks + self.schema_reads +
                self.lookups + self.rows_inspected + self.seed_checks +
                self.dispatch_entries + self.vector_coordinates + self.ranking_checks)

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in vars(self).values()):
            raise ValueError("cost counters must be nonnegative integers")


class _Meter:
    def __init__(self, budget, counters):
        self.cap = budget.max_work_units
        self.count = counters
        self.used = 0

    def can(self, units):
        return self.used + units <= self.cap

    def charge(self, key, units=1):
        if not self.can(units):
            return False
        self.count[key] += units
        self.used += units
        return True


@dataclass(frozen=True)
class GraphView:
    owner: str
    generation: str
    context: str
    scope_version: str
    edges: tuple[EdgeRef, ...]
    slots: tuple[SlotEvidence, ...]
    complete: bool
    reason: str
    seeds: tuple[SeedHit, ...] = ()
    roles: tuple[str, ...] = ()
    depth: int = 1
    cost: ExtractionCost = ExtractionCost()
    domain_dispatch: bool = True
    # This completeness is for the declared bounded selection/roles/depth,
    # never for all HKB knowledge, all geometric candidates, or the real world.

    @property
    def view_digest(self):
        record = json.dumps(asdict(self), ensure_ascii=False, sort_keys=True,
                            separators=(",", ":"), allow_nan=False)
        return sha256(record.encode()).hexdigest()


def _pin(world, owner, request):
    if owner != request.owner or world.version != request.generation:
        raise StaleSnapshot("owner or generation mismatch")
    scope_version = world.scope_versions.get(request.context, "")
    if (request.expected_scope_version is not None and
            request.expected_scope_version != scope_version):
        raise StaleSnapshot("scope version mismatch")
    return scope_version


def _edge(world, row, subject, predicate, context, scope_version, role):
    # The Map owns records and typing. Do not copy or enumerate either index.
    if (row.scope != context or row.subject != subject or row.role != predicate or
            row.origin != "observation" or not all(map(_name, (row.key, row.obj, row.source))) or
            world.entities.get(row.obj) != role.target or
            world.records.get(row.key) != row):
        raise ValueError("lookup returned malformed or non-current observation")
    return EdgeRef(row.key, subject, predicate, row.obj, context, row.source,
                   world.version, 1, "observation", role.functional, scope_version)


def _role_dispatch(schema):
    """Build only a query-local role-domain table, not a graph/fact index."""
    by_domain = {}
    for predicate, role in schema.items():
        by_domain.setdefault(role.domain, []).append((predicate, role))
    return {domain: tuple(pairs) for domain, pairs in by_domain.items()}


def _slot_status(edges, functional):
    if not edges:
        return "missing"
    if functional and len({edge.object for edge in edges}) > 1:
        return "conflict"
    return "observed"


def _seed_hits(world, request, budget, navigation, reasons, meter):
    # Hold at most the number of seeds the output node budget can actually use.
    capacity = min(budget.max_seeds, budget.max_nodes)
    capacity_reason = ("node_budget" if budget.max_nodes < budget.max_seeds
                       else "seed_budget")
    if request.subjects:
        if navigation is not None:
            raise ValueError("direct route does not use navigation")
        if len(request.subjects) > capacity:
            reasons.add(capacity_reason)
        hits = []
        for i in range(min(len(request.subjects), capacity)):
            if not meter.charge("seed_checks"):
                reasons.add("work_budget")
                break
            subject = request.subjects[i]
            if world.entities.get(subject) is None:
                reasons.add("unknown_seed")
                continue
            hits.append(SeedHit(subject, None, None))
        return hits
    if not isinstance(navigation, NavigationBatch):
        raise ValueError("navigation batch required for 64D cue")
    if (navigation.owner, navigation.generation, navigation.context) != (
            request.owner, request.generation, request.context):
        raise StaleSnapshot("navigation owner/generation/context mismatch")
    if type(navigation.candidates) is not tuple:
        raise ValueError("navigation candidates must be a tuple")
    if len(navigation.candidates) > budget.max_candidates:
        reasons.add("candidate_budget")
    if not capacity:
        reasons.add(capacity_reason)
        return []
    if not meter.charge("vector_coordinates", 64):
        reasons.add("work_budget")
        return []
    normalized = _vector(request.cue)
    active = frozenset(request.active_zones)
    hits = []  # maintained in descending score, deterministic tie order
    def key(hit):
        return -hit.score, hit.subject, hit.zone

    for i in range(min(len(navigation.candidates), budget.max_candidates)):
        if not meter.charge("candidate_reads"):
            reasons.add("work_budget")
            break
        candidate = navigation.candidates[i]
        if (not isinstance(candidate, NavigationSeed) or not _name(candidate.subject) or
                type(candidate.zone) is not int or candidate.zone < 0):
            reasons.add("malformed_candidate")
            continue
        if active and candidate.zone not in active:
            continue
        if world.entities.get(candidate.subject) is None:
            reasons.add("unknown_candidate")
            continue
        if not meter.charge("vector_coordinates", 64):
            reasons.add("work_budget")
            break
        try:
            vector = _vector(candidate.vector)
        except ValueError:
            reasons.add("malformed_candidate")
            continue
        score = max(-1., min(1., fsum(a*b for a, b in zip(normalized, vector))))
        if score < request.min_score:
            continue
        hit = SeedHit(candidate.subject, candidate.zone, score)
        # One bounded scan of the selected list, precharged before inspection.
        # Discarded subjects need not be retained: the worst selected rank can
        # only improve; a later better coordinate may re-enter independently.
        if not meter.charge("ranking_checks", len(hits)):
            reasons.add("work_budget")
            break
        insert_at, duplicate_at = 0, None
        for j, old in enumerate(hits):
            if old.subject == hit.subject:
                duplicate_at = j
            if key(old) < key(hit):
                insert_at += 1
        if duplicate_at is not None:
            if key(hits[duplicate_at]) <= key(hit):
                continue
            # A better duplicate cannot be after its original rank.
            hits.pop(duplicate_at)
        elif len(hits) >= capacity:
            reasons.add(capacity_reason)
        hits.insert(insert_at, hit)
        if len(hits) > capacity:
            hits.pop()
    return hits


def extract_view(world, request: GraphRequest, budget: ExtractionBudget, *,
                 owner: str, navigation: NavigationBatch | None = None,
                 expected_fact_type: type | None = None, expected_role_type: type | None = None) -> GraphView:
    """BFS over explicit typed outgoing roles and one context.

    Each functional slot is retrieved atomically or marked truncated: a
    budget cannot hide a contradictory alternative behind a partial answer.
    Missing means the owner returned zero observations in the inspected slot,
    not that a proposition is false. Absent slots remain unresolved.
    """
    if not isinstance(request, GraphRequest) or not isinstance(budget, ExtractionBudget):
        raise ValueError("request and budget required")
    scope_version = _pin(world, owner, request)
    if len(request.roles) > budget.max_roles:
        # Never inspect a hidden subset of declared roles and call it complete.
        return GraphView(owner, world.version, request.context, scope_version, (), (),
                         False, "role_budget", roles=request.roles, depth=request.depth,
                         domain_dispatch=request.domain_dispatch)
    cost = {k: 0 for k in vars(ExtractionCost())}
    meter = _Meter(budget, cost)
    setup = len(request.roles) * (2 if request.domain_dispatch else 1)
    if not meter.can(setup):
        return GraphView(owner, world.version, request.context, scope_version, (), (),
                         False, "work_budget", roles=request.roles, depth=request.depth,
                         domain_dispatch=request.domain_dispatch)
    schema = {}
    for predicate in request.roles:
        meter.charge("schema_reads")
        role = world.schema.get(predicate)
        try:_require_role(role,predicate,expected_role_type)
        except NoncanonicalHKBComponent as exc:
            return GraphView(owner, world.version, request.context, scope_version, (), (),
                             False, str(exc), roles=request.roles, depth=request.depth,
                             cost=ExtractionCost(**cost), domain_dispatch=request.domain_dispatch)
        if role is None:
            raise ValueError("unknown typed role: " + predicate)
        if type(role.functional) is not bool:
            raise ValueError("invalid HKB role schema")
        schema[predicate] = role
    if request.domain_dispatch:
        meter.charge("dispatch_entries", len(schema))
    dispatch = _role_dispatch(schema) if request.domain_dispatch else None
    reasons = set()
    hits = _seed_hits(world, request, budget, navigation, reasons, meter)
    if not hits:
        reasons.add("no_seed")
    queue = deque((h.subject, 0) for h in hits)
    seen = {h.subject for h in hits}
    slots, edges = [], []
    stop = False
    while queue and not stop:
        subject, distance = queue.popleft()
        if distance >= request.depth:
            continue
        kind = world.entities.get(subject)
        pairs = dispatch.get(kind, ()) if dispatch is not None else schema.items()
        for predicate, role in pairs:
            if cost["role_checks"] >= budget.max_role_checks:
                reasons.add("role_check_budget")
                stop = True
                break
            if not meter.charge("role_checks"):
                reasons.add("work_budget")
                stop = True
                break
            if kind != role.domain:
                continue
            if cost["lookups"] >= budget.max_lookups:
                reasons.add("lookup_budget")
                slots.append(SlotEvidence(subject, predicate, role.functional, "truncated", ()))
                stop = True
                break
            if not meter.charge("lookups"):
                reasons.add("work_budget")
                slots.append(SlotEvidence(subject, predicate, role.functional, "truncated", ()))
                stop = True
                break
            rows = world.lookup(request.context, subject, predicate)
            if type(rows) is not tuple:
                raise ValueError("HKB lookup must return an immutable tuple")
            n = len(rows)
            # HKB Map.lookup has O(1) tuple lookup. Do not inspect oversized groups.
            if n > min(budget.max_rows - cost["rows_inspected"],
                       budget.max_edges - len(edges)):
                reasons.add("row_or_edge_budget")
                cost["rows_skipped_before_inspection"] += n
                slots.append(SlotEvidence(subject, predicate, role.functional, "truncated", ()))
                continue
            if not meter.can(n):
                reasons.add("work_budget")
                cost["rows_skipped_before_inspection"] += n
                slots.append(SlotEvidence(subject, predicate, role.functional, "truncated", ()))
                continue
            group = []
            for row in rows:
                meter.charge("rows_inspected")
                # An exact pinned HKB caller may require locally encountered
                # observations to have the actual immutable Fact class.
                # Preserve the charged partial receipt on malformed subtype;
                # do not execute its attribute overrides or expose the slot.
                if expected_fact_type is not None and type(row) is not expected_fact_type:
                    reasons.add("malformed_current_row_type")
                    slots.append(SlotEvidence(subject, predicate, role.functional, "truncated", ()))
                    stop = True
                    break
                edge = _edge(world, row, subject, predicate, request.context,
                             scope_version, role)
                # The actual HKB Map index is key-sorted; reject an adapter that
                # changes this order rather than sorting arbitrary-sized rows.
                if group and group[-1].id >= edge.id:
                    raise ValueError("noncanonical or duplicate observation identity")
                group.append(edge)
            if stop:
                break
            new_nodes = tuple(dict.fromkeys(e.object for e in group if e.object not in seen))
            if len(seen) + len(new_nodes) > budget.max_nodes:
                reasons.add("node_budget")
                slots.append(SlotEvidence(subject, predicate, role.functional, "truncated", ()))
                continue
            status = _slot_status(group, role.functional)
            slots.append(SlotEvidence(subject, predicate, role.functional, status,
                                      tuple(e.id for e in group)))
            edges.extend(group)
            seen.update(new_nodes)
            queue.extend((obj, distance+1) for obj in new_nodes)
    cost["accepted_edges"] = len(edges)
    cost["accepted_nodes"] = len(seen)
    _pin(world, owner, request)  # fail closed if a dynamic adapter changed pins
    if world.scope_versions.get(request.context, "") != scope_version:
        raise StaleSnapshot("scope version changed during extraction")
    return GraphView(owner, world.version, request.context, scope_version,
                     tuple(edges), tuple(slots), not reasons,
                     "complete" if not reasons else "+".join(sorted(reasons)),
                     tuple(hits), request.roles, request.depth, ExtractionCost(**cost),
                     request.domain_dispatch)


@dataclass(frozen=True)
class Verification:
    ok: bool
    reason: str
    lookups: int = 0
    rows_inspected: int = 0
    role_checks: int = 0
    schema_reads: int = 0
    reached: tuple[tuple[str, int], ...] = ()
    dispatch_entries: int = 0
    seed_checks: int = 0
    view_edge_checks: int = 0
    view_slot_checks: int = 0

    @property
    def work_units(self):
        return (self.lookups + self.rows_inspected + self.role_checks + self.schema_reads +
                self.dispatch_entries + self.seed_checks + self.view_edge_checks +
                self.view_slot_checks)


def matches_direct_view_request(view: GraphView, request: GraphRequest, scope_version: str) -> bool:
    """Bind a producer's direct view to the caller's known typed request.

    Independent current-slot replay only validates a view's *self-declared*
    scope/roles/seeds. Wrappers must also reject valid foreign views before
    projecting results. Applicable callers supply already known named seeds,
    so a budget-limited direct scan may emit only an ordered prefix; complete
    views require every declared seed. This is not a geometry authentication.
    Callers precharge bounded metadata/seed comparisons.
    """
    if (type(view) is not GraphView or type(request) is not GraphRequest or
            not request.subjects or request.cue or
            (view.owner, view.generation, view.context, view.scope_version,
             view.roles, view.depth, view.domain_dispatch) !=
            (request.owner, request.generation, request.context, scope_version,
             request.roles, request.depth, request.domain_dispatch) or
            type(view.complete) is not bool or type(view.seeds) is not tuple or
            len(view.seeds) > len(request.subjects) or
            (view.complete and len(view.seeds) != len(request.subjects))):
        return False
    return all(type(h) is SeedHit and h == SeedHit(subject, None, None)
               for h, subject in zip(view.seeds, request.subjects))


def verify_current_view(world, view: GraphView, budget: ExtractionBudget, *, owner: str,
                        expected_fact_type: type | None = None, expected_role_type: type | None = None):
    """Revalidate current refs and slot closure without trusting the view digest.

    A complete view additionally has all typed slots reachable from its chosen
    seeds to the declared depth. This verifies neither the external navigation
    candidate producer nor coverage outside those seeds/roles/depth.
    """
    if not isinstance(view, GraphView) or not isinstance(budget, ExtractionBudget):
        return Verification(False, "invalid_view")
    counts = dict(lookups=0, rows_inspected=0, role_checks=0, schema_reads=0,
                  dispatch_entries=0, seed_checks=0, view_edge_checks=0,
                  view_slot_checks=0)
    meter = _Meter(budget, counts)
    distances = {}

    def result(ok, reason):
        reached = tuple(distances.items()) if ok else ()
        return Verification(ok, reason, reached=reached, **counts)
    if (not all(map(_name, (view.owner, view.generation, view.context))) or
            type(view.scope_version) is not str or
            view.owner != owner or view.generation != world.version or
            view.scope_version != world.scope_versions.get(view.context, "")):
        return result(False, "stale_view")
    if (type(view.edges) is not tuple or type(view.slots) is not tuple or
            type(view.seeds) is not tuple or type(view.roles) is not tuple or
            type(view.depth) is not int or view.depth < 1 or type(view.complete) is not bool or
            type(view.domain_dispatch) is not bool or not isinstance(view.cost, ExtractionCost) or
            len(view.edges) > budget.max_edges or len(view.slots) > budget.max_lookups + 1 or
            len(view.seeds) > budget.max_seeds or len(view.roles) > budget.max_roles):
        return result(False, "verification_budget_or_malformed_view")
    if not _names(view.roles) or len(set(view.roles)) != len(view.roles):
        return result(False, "malformed_roles")
    role_set = frozenset(view.roles)
    by_id, by_slot, referenced = {}, {}, set()
    for edge in view.edges:
        if not meter.charge("view_edge_checks"):
            return result(False, "work_budget")
        if (not isinstance(edge, EdgeRef) or
                not all(map(_name, (edge.id, edge.subject, edge.predicate, edge.object,
                                    edge.context, edge.source, edge.version))) or
                type(edge.scope_version) is not str or edge.id in by_id or
                type(edge.polarity) is not int or edge.polarity != 1 or
                type(edge.functional) is not bool or type(edge.status) is not str or
                edge.status != "observation"):
            return result(False, "duplicate_or_malformed_edge")
        by_id[edge.id] = edge
    reported_total = 0
    for slot in view.slots:
        if not meter.charge("view_slot_checks"):
            return result(False, "work_budget")
        if not isinstance(slot, SlotEvidence) or not _name(slot.subject) or not _name(slot.predicate):
            return result(False, "malformed_slot")
        key = (slot.subject, slot.predicate)
        if not meter.charge("schema_reads"):
            return result(False, "work_budget")
        role = world.schema.get(slot.predicate)
        try:_require_role(role,slot.predicate,expected_role_type)
        except NoncanonicalHKBComponent as exc:return result(False,str(exc))
        if (key in by_slot or role is None or slot.predicate not in role_set or
                type(slot.functional) is not bool or slot.functional != role.functional or
                world.entities.get(slot.subject) != role.domain or type(slot.edge_ids) is not tuple):
            return result(False, "malformed_slot")
        # Bound actual row re-inspections by the reported bounded edge count,
        # even for a forged view that repeats identifiers across slots.
        if len(slot.edge_ids) > len(view.edges)-reported_total:
            return result(False, "reported_edge_budget")
        reported_total += len(slot.edge_ids)
        by_slot[key] = slot
        if slot.status == "truncated":
            if slot.edge_ids or view.complete:
                return result(False, "truncated_slot_claim")
            continue
        if counts["lookups"] >= budget.max_lookups:
            return result(False, "lookup_budget")
        if not meter.charge("lookups"):
            return result(False, "work_budget")
        actual = world.lookup(view.context, slot.subject, slot.predicate)
        if type(actual) is not tuple:
            return result(False, "malformed_current_slot")
        if len(actual) != len(slot.edge_ids):
            return result(False, "slot_cardinality_mismatch")
        if len(actual) > budget.max_rows - counts["rows_inspected"]:
            return result(False, "row_budget")
        if not meter.can(len(actual)):
            return result(False, "work_budget")
        try:
            group = []
            for row in actual:
                meter.charge("rows_inspected")
                if expected_fact_type is not None and type(row) is not expected_fact_type:
                    return result(False, "malformed_current_row_type")
                edge = _edge(world, row, slot.subject, slot.predicate,
                             view.context, view.scope_version, role)
                if group and group[-1].id >= edge.id:
                    return result(False, "noncanonical_current_slot")
                group.append(edge)
        except (ValueError, AttributeError, TypeError):
            return result(False, "malformed_current_row")
        ids = tuple(e.id for e in group)
        if (len(set(ids)) != len(ids) or ids != slot.edge_ids or
                slot.status != _slot_status(group, slot.functional) or
                any(by_id.get(e.id) != e or e.id in referenced for e in group)):
            return result(False, "slot_or_provenance_mismatch")
        referenced.update(ids)
    if set(by_id) != referenced:
        return result(False, "unreferenced_edge")
    seeds = []
    for h in view.seeds:
        if not meter.charge("seed_checks"):
            return result(False, "work_budget")
        if (not isinstance(h, SeedHit) or not _name(h.subject) or
                world.entities.get(h.subject) is None or
                (h.zone is not None and (type(h.zone) is not int or h.zone < 0)) or
                (h.score is not None and (type(h.score) is not float or
                                         not isfinite(h.score) or not -1. <= h.score <= 1.)) or
                ((h.zone is None) != (h.score is None))):
            return result(False, "invalid_seed")
        seeds.append(h.subject)
    if len(set(seeds)) != len(seeds) or len(seeds) > budget.max_nodes:
        return result(False, "seed_budget_or_duplicate")
    # Prove reachability of admitted slots, plus completeness iff claimed.
    queue = deque((subject, 0) for subject in seeds)
    seen, visited_slots = set(seeds), set()
    distances.update((subject, 0) for subject in seeds)
    schema = {}
    for predicate in view.roles:
        if not meter.charge("schema_reads"):
            return result(False, "work_budget")
        role = world.schema.get(predicate)
        try:_require_role(role,predicate,expected_role_type)
        except NoncanonicalHKBComponent as exc:return result(False,str(exc))
        if role is None:
            return result(False, "unknown_role")
        schema[predicate] = role
    dispatch = None
    if view.complete and view.domain_dispatch:
        if not meter.charge("dispatch_entries", len(schema)):
            return result(False, "work_budget")
        dispatch = _role_dispatch(schema)
    local_slots = {}
    if not view.complete:
        # An incomplete view claims only reported slots. Re-verification need
        # not scan every unreported role at every newly reached node.
        for subject, predicate in by_slot:
            local_slots.setdefault(subject, []).append((predicate, schema[predicate]))
    while queue:
        subject, distance = queue.popleft()
        if distance >= view.depth:
            continue
        kind = world.entities.get(subject)
        pairs = ((dispatch.get(kind, ()) if dispatch is not None else schema.items())
                 if view.complete else local_slots.get(subject, ()))
        for predicate, role in pairs:
            if counts["role_checks"] >= budget.max_role_checks:
                return result(False, "role_check_budget")
            if not meter.charge("role_checks"):
                return result(False, "work_budget")
            if kind != role.domain:
                continue
            key = subject, predicate
            slot = by_slot.get(key)
            if slot is None:
                if view.complete:
                    return result(False, "missing_closed_slot")
                continue
            visited_slots.add(key)
            for edge_id in slot.edge_ids:
                target = by_id[edge_id].object
                if target not in seen:
                    if len(seen) >= budget.max_nodes:
                        return result(False, "node_budget")
                    seen.add(target)
                    distances[target] = distance + 1
                    queue.append((target, distance + 1))
    # A marked truncation can be the one extra slot after lookup exhaustion;
    # all admitted evidence must still be reachable.
    if set(by_slot) != visited_slots:
        return result(False, "unreachable_slot")
    if view.complete and not seeds:
        return result(False, "empty_complete_view")
    if (view.generation != world.version or
            view.scope_version != world.scope_versions.get(view.context, "")):
        return result(False, "stale_view")
    return result(True, "current_closed_slots")

@dataclass(frozen=True)
class GraphExtension:
    view: GraphView
    cost: ExtractionCost  # incremental new work only; base verification separate
    verification: Verification
    status: str  # extended | partial | unchanged | refused

    @property
    def work_units(self):
        return self.cost.work_units + self.verification.work_units


def extend_view(world, view: GraphView, targets: tuple[tuple[str, str], ...],
                budget: ExtractionBudget, *, owner: str,
                verification_budget: ExtractionBudget | None = None,
                max_total_work_units: int | None = None) -> GraphExtension:
    """Read only explicitly requested additional slots from a current view.

    Reverify prior evidence first. Slots must be reachable in the old view and
    use its declared roles. Previously closed slots are never replaced. Newly
    reached subjects can be explored on a subsequent recurrent step, not
    implicitly in this one. Budget controls incremental work and newly
    accepted edges/nodes; verification_budget also limits total output size.
    Optional max_total_work_units shares one pooled budget between prior
    verification and incremental expansion; final view re-verification is a
    separate explicit operation.
    """
    if not isinstance(budget, ExtractionBudget):
        raise ValueError("incremental budget required")
    total = verification_budget if verification_budget is not None else budget
    if not isinstance(total, ExtractionBudget):
        raise ValueError("verification budget required")
    if (max_total_work_units is not None and
            (type(max_total_work_units) is not int or max_total_work_units < 0)):
        raise ValueError("combined work cap must be a nonnegative integer")
    prior_budget = (total if max_total_work_units is None else
                    replace(total, max_work_units=min(total.max_work_units,
                                                     max_total_work_units)))
    prior = verify_current_view(world, view, prior_budget, owner=owner)
    if not prior.ok:
        return GraphExtension(view, ExtractionCost(), prior, "refused")
    if type(targets) is not tuple:
        raise ValueError("targets must be a tuple of (subject, predicate)")
    if max_total_work_units is not None:
        budget = replace(budget, max_work_units=min(budget.max_work_units,
                                                    max_total_work_units-prior.work_units))
    # Target processing is independently bounded, including invalid/closed slots.
    # A caller cannot force an unbounded iteration by passing an enormous tuple.
    cap = min(len(targets), budget.max_role_checks)
    reasons = {"target_budget"} if cap < len(targets) else set()
    original_slots = {(s.subject, s.predicate): s for s in view.slots}
    slots = dict(original_slots)
    old_distances = dict(prior.reached)
    nodes = set(old_distances)
    edges = list(view.edges)
    depth = view.depth
    count = {k: 0 for k in vars(ExtractionCost())}
    meter = _Meter(budget, count)
    closed_slots = sum(s.status != "truncated" for s in slots.values())
    schema = {}
    seen_targets = set()
    for i in range(cap):
        if not meter.charge("role_checks"):
            reasons.add("work_budget")
            break
        target = targets[i]
        if type(target) is not tuple or len(target) != 2 or not all(map(_name, target)):
            reasons.add("malformed_target")
            continue
        subject, predicate = target
        if target in seen_targets:
            reasons.add("duplicate_target")
            continue
        seen_targets.add(target)
        if subject not in old_distances or predicate not in view.roles:
            reasons.add("unreachable_or_undeclared_target")
            continue
        old_slot = slots.get(target)
        if old_slot is not None and old_slot.status != "truncated":
            # The base verifier has already checked exact closure, including
            # observed contradictions and missing (open-world) slots.
            continue
        if predicate not in schema:
            if count["schema_reads"] >= budget.max_roles:
                reasons.add("role_budget")
                continue
            if not meter.charge("schema_reads"):
                reasons.add("work_budget")
                continue
            schema[predicate] = world.schema.get(predicate)
        role = schema[predicate]
        if role is None or world.entities.get(subject) != role.domain:
            reasons.add("ill_typed_target")
            continue
        if count["lookups"] >= budget.max_lookups:
            reasons.add("lookup_budget")
            continue
        if old_slot is None and len(slots) >= min(total.max_lookups, total.max_role_checks):
            # Need a total verifier capable of rechecking all closed slots.
            reasons.add("total_slot_budget")
            continue
        if not meter.charge("lookups"):
            reasons.add("work_budget")
            continue
        rows = world.lookup(view.context, subject, predicate)
        if type(rows) is not tuple:
            raise ValueError("HKB lookup must return immutable tuple")
        n = len(rows)
        if n > min(budget.max_rows-count["rows_inspected"],
                   budget.max_edges-count["accepted_edges"],
                   total.max_edges-len(edges), total.max_rows-len(edges)):
            reasons.add("row_or_edge_budget")
            count["rows_skipped_before_inspection"] += n
            # No partial slot is exposed. Previously truncated remains so;
            # previously absent remains unresolved.
            continue
        if not meter.can(n):
            reasons.add("work_budget")
            count["rows_skipped_before_inspection"] += n
            continue
        # The resulting incomplete view can be revalidated within total cap:
        # each admitted edge is validated + read, each slot checked + schema
        # lookup + traversed; closed slot lookup, role and seed checks follow.
        projected_slots = len(slots) + int(old_slot is None)
        projected_work = (2*(len(edges)+n) + 3*projected_slots +
                          closed_slots+1 + len(view.roles) + len(view.seeds))
        if projected_work > total.max_work_units:
            reasons.add("total_work_budget")
            count["rows_skipped_before_inspection"] += n
            continue
        group = []
        for row in rows:
            meter.charge("rows_inspected")
            edge = _edge(world, row, subject, predicate, view.context,
                         view.scope_version, role)
            if group and group[-1].id >= edge.id:
                raise ValueError("noncanonical or duplicate observation identity")
            group.append(edge)
        new_nodes = {e.object for e in group} - nodes
        if (count["accepted_nodes"]+len(new_nodes) > budget.max_nodes or
                len(nodes)+len(new_nodes) > total.max_nodes):
            reasons.add("node_budget")
            continue
        closed_slots += 1
        slots[target] = SlotEvidence(subject, predicate, role.functional,
                                     _slot_status(group, role.functional),
                                     tuple(e.id for e in group))
        edges.extend(group)
        nodes.update(new_nodes)
        count["accepted_edges"] += len(group)
        count["accepted_nodes"] += len(new_nodes)
        depth = max(depth, old_distances[subject]+1)
    if (world.version != view.generation or
            world.scope_versions.get(view.context, "") != view.scope_version):
        raise StaleSnapshot("scope or generation changed during extension")
    incremental = ExtractionCost(**count)
    changed = slots != original_slots
    if not changed:
        return GraphExtension(view, incremental, prior,
                              "partial" if reasons else "unchanged")
    # Keep counters cumulative on the view, actual incremental counters on
    # GraphExtension. Base verification is deliberately accounted separately.
    cumulative = {k: getattr(view.cost, k)+v for k, v in count.items()}
    cumulative["accepted_edges"] = len(edges)
    cumulative["accepted_nodes"] = len(nodes)
    reason_codes = set(view.reason.split("+")) - {"complete"}
    reason_codes.update(reasons | {"targeted_extension"})
    extended = GraphView(view.owner, view.generation, view.context, view.scope_version,
                         tuple(edges), tuple(slots.values()), False,
                         "+".join(sorted(reason_codes)), view.seeds, view.roles, depth,
                         ExtractionCost(**cumulative), view.domain_dispatch)
    return GraphExtension(extended, incremental, prior,
                          "partial" if reasons else "extended")
