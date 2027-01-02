"""Path-directed GOA extraction: a finite trie over declared typed HKB paths.

The trie is an ephemeral execution plan, not an inference program, new HKB
memory, geometry, or claim of law validity. It closes only actual owner slots
needed for a finite set of supplied chains. Proof logic remains independent.
"""
from collections import deque
from dataclasses import asdict, dataclass
from hashlib import sha256
import json

from .extraction import (ExtractionBudget, ExtractionCost, GraphView, SeedHit,
                         SlotEvidence, StaleSnapshot, _Meter, _edge, _name,
                         _names, _slot_status, _local_component_types,
                         _require_role, NoncanonicalHKBComponent)

MAX_PATHS = 64
MAX_PATH_LENGTH = 16


@dataclass(frozen=True)
class PathSpec:
    id: str
    chain: tuple[str, ...]
    guard: tuple[str, str] | None = None
    fit_versions: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if (not _name(self.id) or type(self.chain) is not tuple or
                not 1 <= len(self.chain) <= MAX_PATH_LENGTH or not _names(self.chain)):
            raise ValueError("invalid bounded declared path")
        if self.guard is not None and (type(self.guard) is not tuple or
                                      len(self.guard) != 2 or not _names(self.guard)):
            raise ValueError("invalid path guard")
        if (type(self.fit_versions) is not tuple or len(self.fit_versions) > MAX_PATHS or
                any(type(pin) is not tuple or len(pin) != 2 or not _names(pin)
                    for pin in self.fit_versions)):
            raise ValueError("invalid law version pins")

    @classmethod
    def from_hkb(cls, law):
        return cls(law.key, law.path, law.guard, law.fit_versions)


@dataclass(frozen=True)
class PathPlan:
    owner: str
    generation: str
    context: str
    subject: str
    head: str
    paths: tuple[PathSpec, ...]
    expected_scope_version: str | None = None

    def __post_init__(self):
        if not all(map(_name, (self.owner, self.generation, self.context,
                               self.subject, self.head))):
            raise ValueError("plan must pin owner, generation, context and head")
        if (type(self.paths) is not tuple or len(self.paths) > MAX_PATHS or
                any(not isinstance(p, PathSpec) for p in self.paths) or
                len({p.id for p in self.paths}) != len(self.paths)):
            raise ValueError("distinct bounded PathSpecs required")
        if self.expected_scope_version is not None and type(self.expected_scope_version) is not str:
            raise ValueError("invalid scope version")

    @property
    def digest(self):
        return sha256(json.dumps(asdict(self), ensure_ascii=False, sort_keys=True,
                                 separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    @property
    def roles(self):
        # Canonical declaration; no HKB role enumeration.
        names = {self.head}
        for path in self.paths:
            names.update(path.chain)
            if path.guard:
                names.add(path.guard[0])
        return tuple(sorted(names))


@dataclass(frozen=True)
class PlanLimits:
    max_paths: int = 32
    max_path_length: int = 8
    max_states: int = 512

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in vars(self).values()):
            raise ValueError("nonnegative plan limits required")


@dataclass(frozen=True)
class PlanCost:
    declaration_checks: int = 0
    pin_checks: int = 0
    guard_checks: int = 0
    trie_steps: int = 0
    state_steps: int = 0
    cache_checks: int = 0
    transition_edges: int = 0

    @property
    def work_units(self):
        return sum(vars(self).values())


@dataclass(frozen=True)
class PlannedExtraction:
    view: GraphView
    plan_digest: str
    complete: bool
    status: str
    active_paths: tuple[str, ...]
    inactive_paths: tuple[str, ...]
    stale_paths: tuple[str, ...]
    conflict_slots: tuple[tuple[str, str], ...]
    plan_cost: PlanCost
    trie_nodes: int = 0
    cache_hits: int = 0
    # Complete means the declared plan, after closed guards and observed
    # conflict decisions, has no unresolved required slot. GraphView.complete
    # remains False: unrequested role permutations were intentionally omitted.

    @property
    def work_units(self):
        return self.view.cost.work_units + self.plan_cost.work_units

    @property
    def receipt(self):
        record = {"view": self.view.view_digest, "plan": self.plan_digest,
                  "complete": self.complete, "status": self.status,
                  "active": self.active_paths, "inactive": self.inactive_paths,
                  "stale": self.stale_paths, "conflicts": self.conflict_slots,
                  "plan_cost": asdict(self.plan_cost), "trie_nodes": self.trie_nodes,
                  "cache_hits": self.cache_hits}
        return sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def extract_path_view(world, plan: PathPlan, budget: ExtractionBudget, *,
                      owner: str, limits: PlanLimits = PlanLimits()) -> PlannedExtraction:
    """Read head and guard closures; traverse only active ordered path prefixes.

    Lookup cache is per query/snapshot and contains only admitted local slots.
    All schema, role, lookup, row and plan state operations are precharged
    under the same logical-work cap. The owner Map is never mutated or scanned.
    """
    if not isinstance(plan, PathPlan) or not isinstance(budget, ExtractionBudget):
        raise ValueError("plan and budget required")
    if not isinstance(limits, PlanLimits):
        raise ValueError("explicit plan limits required")
    scope_version = world.scope_versions.get(plan.context, "")
    if (owner != plan.owner or world.version != plan.generation or
            (plan.expected_scope_version is not None and
             plan.expected_scope_version != scope_version)):
        raise StaleSnapshot("owner/generation/scope pin mismatch")
    extraction_keys = tuple(vars(ExtractionCost()))
    plan_keys = tuple(vars(PlanCost()))
    counters = {k: 0 for k in extraction_keys + plan_keys}
    meter = _Meter(budget, counters)
    reasons = set()
    roles = plan.roles
    depth = max((len(p.chain) for p in plan.paths), default=1)
    slots, groups, edges, nodes = {}, {}, [], set()
    seeds = ()
    active, inactive, stale = [], [], []
    conflicts = set()
    trie_nodes, cache_hits = 0, 0

    def finish(decisive=None):
        if (world.version != plan.generation or
                world.scope_versions.get(plan.context, "") != scope_version):
            raise StaleSnapshot("scope or generation changed during path plan")
        malformed=any(x.startswith(("nonexact_HKB_","noncanonical_HKB_")) for x in reasons)
        counters["accepted_edges"] = 0 if malformed else len(edges)
        counters["accepted_nodes"] = 0 if malformed else len(nodes)
        ec = ExtractionCost(**{k: counters[k] for k in extraction_keys})
        pc = PlanCost(**{k: counters[k] for k in plan_keys})
        complete = not reasons
        status = (decisive if decisive is not None else "plan_closed" if complete
                  else "+".join(sorted(reasons)))
        view = GraphView(owner, world.version, plan.context, scope_version,
                         () if malformed else tuple(edges), () if malformed else tuple(slots.values()), False,
                         "declared_path_view+"+status, () if malformed else seeds, roles, depth, ec,
                         domain_dispatch=False)
        return PlannedExtraction(view, plan.digest, complete, status, () if malformed else tuple(active),
                                 () if malformed else tuple(inactive), () if malformed else tuple(stale), () if malformed else tuple(sorted(conflicts)),
                                 pc, trie_nodes, cache_hits)

    def charge(key, n=1):
        if not meter.charge(key, n):
            reasons.add("work_budget")
            return False
        return True

    if len(plan.paths) > limits.max_paths or depth > limits.max_path_length:
        reasons.add("plan_shape_budget")
        return finish()
    if len(roles) > budget.max_roles:
        reasons.add("role_budget")
        return finish()
    # Charge all declared tokens before compiling active paths. Input shape
    # validation and digest serialization are bounded by PlanLimits, not timed.
    declarations = 1 + sum(1+len(p.chain)+(2 if p.guard else 0)
                           for p in plan.paths)
    if not charge("declaration_checks", declarations):
        return finish()
    if not meter.can(len(roles)):
        reasons.add("work_budget")
        return finish()
    try:role_type,fact_type=_local_component_types(world)
    except NoncanonicalHKBComponent as exc:
        reasons.add(str(exc));return finish()
    schema = {}
    for predicate in roles:
        charge("schema_reads")
        role = world.schema.get(predicate)
        try:_require_role(role,predicate,role_type)
        except NoncanonicalHKBComponent as exc:
            reasons.add(str(exc));return finish()
        if role is None or type(role.functional) is not bool:
            reasons.add("unknown_role")
            return finish()
        schema[predicate] = role
    if budget.max_seeds < 1 or budget.max_nodes < 1:
        reasons.add("seed_budget")
        return finish()
    if not charge("seed_checks"):
        return finish()
    if world.entities.get(plan.subject) is None:
        reasons.add("unknown_seed")
        return finish()
    seeds = (SeedHit(plan.subject, None, None),)
    nodes.add(plan.subject)

    def read_slot(subject, predicate):
        """One current typed slot, fully admitted or unresolved."""
        nonlocal cache_hits
        if counters["role_checks"] >= budget.max_role_checks:
            reasons.add("role_check_budget")
            return None, ()
        if not charge("role_checks"):
            return None, ()
        role = schema[predicate]
        if world.entities.get(subject) != role.domain:
            reasons.add("ill_typed_path")
            return None, ()
        if not charge("cache_checks"):
            return None, ()
        key = subject, predicate
        if key in slots:
            cache_hits += 1
            return slots[key], groups[key]

        def truncate(reason):
            reasons.add(reason)
            slot = SlotEvidence(subject, predicate, role.functional, "truncated", ())
            # Only mark a truncation if this does not exceed verifier's slot
            # shape bound. Otherwise absence stays unresolved.
            if len(slots) < budget.max_lookups + 1:
                slots[key], groups[key] = slot, ()
            return slot, ()

        if counters["lookups"] >= budget.max_lookups:
            return truncate("lookup_budget")
        if not charge("lookups"):
            return truncate("work_budget")
        rows = world.lookup(plan.context, subject, predicate)
        if type(rows) is not tuple:
            raise ValueError("HKB lookup must return immutable tuple")
        n = len(rows)
        if n > min(budget.max_rows-counters["rows_inspected"],
                   budget.max_edges-len(edges)):
            counters["rows_skipped_before_inspection"] += n
            return truncate("row_or_edge_budget")
        if not meter.can(n):
            counters["rows_skipped_before_inspection"] += n
            return truncate("work_budget")
        group = []
        for row in rows:
            charge("rows_inspected")
            if fact_type is not None and type(row) is not fact_type:
                return truncate("nonexact_HKB_Fact_type")
            edge = _edge(world, row, subject, predicate, plan.context,
                         scope_version, role)
            if group and group[-1].id >= edge.id:
                raise ValueError("noncanonical or duplicate observation identity")
            group.append(edge)
        new_nodes = {e.object for e in group} - nodes
        if len(nodes) + len(new_nodes) > budget.max_nodes:
            return truncate("node_budget")
        status = _slot_status(group, role.functional)
        slot = SlotEvidence(subject, predicate, role.functional, status,
                            tuple(e.id for e in group))
        slots[key], groups[key] = slot, tuple(group)
        edges.extend(group)
        nodes.update(new_nodes)
        if status == "conflict":
            conflicts.add(key)
        return slot, groups[key]

    # The conclusion slot must be closed for positive derivation. A real head
    # conflict alone is a decisive refusal; never search for an escape route.
    head, _ = read_slot(plan.subject, plan.head)
    if head is None or head.status == "truncated":
        return finish()
    if head.status == "conflict":
        return finish("head_conflict")
    trie = {}
    for path in plan.paths:
        valid = True
        for scope, pin in path.fit_versions:
            if not charge("pin_checks"):
                valid = False
                break
            if world.scope_versions.get(scope) != pin:
                valid = False
                stale.append(path.id)
                reasons.add("stale_path_law")
                break
        if not valid:
            continue
        if path.guard:
            if not charge("guard_checks"):
                continue
            predicate, value = path.guard
            role = schema[predicate]
            if not role.functional or world.entities.get(value) != role.target:
                reasons.add("invalid_guard")
                continue
            guard, refs = read_slot(plan.subject, predicate)
            if "nonexact_HKB_Fact_type" in reasons:return finish()
            if guard is None or guard.status == "truncated":
                continue
            if guard.status == "conflict":
                # Proof must refuse this observed clash, not activate either.
                inactive.append(path.id)
                continue
            if not any(edge.object == value for edge in refs):
                inactive.append(path.id)
                continue
        active.append(path.id)
        node = trie
        for predicate in path.chain:
            if not charge("trie_steps"):
                break
            if predicate not in node:
                node[predicate] = {}
                trie_nodes += 1
            node = node[predicate]

    # Product states are (specific trie position, actual subject). Same
    # subject at a different role-sequence position is a different state.
    # Shared prefixes execute once; local slot cache also covers repeated-role
    # cycles and convergent paths without repeated HKB lookups.
    queue = deque([(trie, (plan.subject,))])
    stop = False
    while queue and not stop:
        node, frontier = queue.popleft()
        for predicate, child in node.items():
            next_nodes = {}
            for subject in frontier:
                if counters["state_steps"] >= limits.max_states:
                    reasons.add("state_budget")
                    stop = True
                    break
                if not charge("state_steps"):
                    stop = True
                    break
                slot, refs = read_slot(subject, predicate)
                if "nonexact_HKB_Fact_type" in reasons:return finish()
                if slot is None or slot.status != "observed":
                    continue
                if not child:
                    continue  # leaf needs closure, not another frontier
                if not charge("transition_edges", len(refs)):
                    stop = True
                    break
                for edge in refs:
                    next_nodes.setdefault(edge.object, None)
            if stop:
                break
            if next_nodes and child:
                queue.append((child, tuple(next_nodes)))
    return finish()
