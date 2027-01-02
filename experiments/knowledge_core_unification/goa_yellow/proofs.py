"""GOA-YELLOW: bounded symbolic reading over a query-local HKB GraphView.

No memory writes, geometry construction, implicit transitivity, or physical
execution. Completeness is slot-local, never inferred from an absent posting.
A declared Rule is an inference policy assumption, not automatically a fact.
Every positive hop is supported by all matching current receipts in a closed
slot. A digest is diagnostic integrity, not an authority or native read lease.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from typing import Callable, Mapping, Protocol

MAX_RULES = 32
MAX_DEPTH = 8
MAX_VIEW_EDGES = 4096
MAX_VIEW_SLOTS = 4096
MAX_WORK = 1_000_000
MAX_ROUNDS = 16
MAX_PREFIX_STATES = 4096


class EdgeLike(Protocol):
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


class SlotLike(Protocol):
    subject: str
    predicate: str
    functional: bool
    status: str
    edge_ids: tuple[str, ...]


class ViewLike(Protocol):
    owner: str
    generation: str
    context: str
    scope_version: str
    edges: tuple[EdgeLike, ...]
    slots: tuple[SlotLike, ...]
    view_digest: str


@dataclass(frozen=True, order=True)
class SlotKey:
    subject: str
    predicate: str


@dataclass(frozen=True)
class Query:
    subject: str
    predicate: str
    object: str | None = None


@dataclass(frozen=True)
class Rule:
    """Explicit head predicate from a nonempty ordered, directed body chain."""
    id: str
    conclusion: str
    chain: tuple[str, ...]
    guard: tuple[str, str] | None = None
    sources: tuple[str, ...] = ()
    fit_versions: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_hkb(cls, world, law, subject):
        """Use HKB's own schema check; never infer law validation from a path."""
        from .extraction import _checked_hkb_law
        _checked_hkb_law(world,law,subject)
        return cls(law.key, law.head, law.path, law.guard, law.sources,
                   law.fit_versions)


@dataclass(frozen=True, order=True)
class Receipt:
    id: str
    source: str
    version: str
    scope_version: str


@dataclass(frozen=True, order=True)
class Hop:
    subject: str
    predicate: str
    object: str
    receipts: tuple[Receipt, ...]


@dataclass(frozen=True)
class Witness:
    object: str
    rule: str | None
    hops: tuple[Hop, ...]
    guards: tuple[Hop, ...] = ()


@dataclass(frozen=True)
class ReasonResult:
    # fact / derived / hypothesis / unknown / refused / budget_exhausted
    status: str
    reason: str
    query: Query
    owner: str
    context: str
    generation: str
    scope_version: str
    view_digest: str
    rule_digest: str
    witnesses: tuple[Witness, ...] = ()
    unresolved: tuple[SlotKey, ...] = ()
    conflicts: tuple[SlotKey, ...] = ()
    work: int = 0
    complete: bool = False
    execution_permitted: bool = False

    @property
    def certificate(self) -> str:
        """Pin semantic output and scope to exact receipts; never a lease."""
        payload = (
            self.status, self.reason, self.query.subject, self.query.predicate,
            self.query.object, self.owner, self.context, self.generation,
            self.scope_version, self.view_digest, self.rule_digest,
            tuple((w.object, w.rule, _serialize_hops(w.hops),
                   _serialize_hops(w.guards)) for w in self.witnesses),
            tuple((k.subject, k.predicate) for k in self.unresolved),
            tuple((k.subject, k.predicate) for k in self.conflicts),
            self.work, self.complete, self.execution_permitted,
        )
        return _digest(payload)


@dataclass(frozen=True)
class Expansion:
    """Caller-supplied same-snapshot expansion and charged extraction work."""
    view: ViewLike
    work: int
    stop: str | None = None


@dataclass(frozen=True)
class RecurrentResult:
    final: ReasonResult
    rounds: tuple[ReasonResult, ...]
    extraction_work: int
    work: int
    stop: str
    execution_permitted: bool = False


class _Exhausted(Exception):
    pass


class _Invalid(Exception):
    pass


class _Meter:
    def __init__(self, budget):
        if type(budget) is not int or not 0 <= budget <= MAX_WORK:
            raise ValueError("invalid reasoning work budget")
        self.budget = budget
        self.work = 0

    def charge(self, n=1):
        if self.work + n > self.budget:
            raise _Exhausted
        self.work += n


def _serialize_hops(hops):
    return tuple((h.subject, h.predicate, h.object,
                  tuple((r.id, r.source, r.version, r.scope_version)
                        for r in h.receipts)) for h in hops)


def _digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _name(value):
    return type(value) is str and 0 < len(value) <= 1024


def _rule_digest(rules):
    return _digest(tuple((r.id, r.conclusion, r.chain, r.guard, r.sources, r.fit_versions) for r in rules))


def _check_request(query, rules):
    if not isinstance(query, Query) or not _name(query.subject) or not _name(query.predicate):
        raise ValueError("invalid query")
    if query.object is not None and not _name(query.object):
        raise ValueError("invalid object")
    if type(rules) is not tuple or len(rules) > MAX_RULES:
        raise ValueError("rules must be a bounded tuple")
    ids = set()
    for r in rules:
        if not isinstance(r, Rule) or not _name(r.id) or not _name(r.conclusion):
            raise ValueError("invalid rule")
        if r.id in ids or type(r.chain) is not tuple or not 1 <= len(r.chain) <= MAX_DEPTH:
            raise ValueError("duplicate rule or invalid depth")
        if not all(_name(p) for p in r.chain):
            raise ValueError("invalid rule predicate")
        if r.guard is not None and (type(r.guard) is not tuple or len(r.guard) != 2 or not all(_name(x) for x in r.guard)):
            raise ValueError("invalid rule guard")
        if type(r.sources) is not tuple or len(r.sources) > MAX_VIEW_EDGES or not all(_name(x) for x in r.sources):
            raise ValueError("invalid source groups")
        if type(r.fit_versions) is not tuple or len(r.fit_versions) > MAX_VIEW_SLOTS or any(type(x) is not tuple or len(x) != 2 or not all(_name(y) for y in x) for x in r.fit_versions):
            raise ValueError("invalid fit-version pins")
        ids.add(r.id)
    return tuple(sorted(rules, key=lambda r: r.id))


def _stamp(view):
    return (view.owner, view.context, view.generation, view.scope_version)


class _Index:
    """Ephemeral bounded query index. All rows must be pinned to the same view."""

    def __init__(self, view, meter):
        if not all(_name(x) for x in _stamp(view)[:3]) or type(view.scope_version) is not str:
            raise _Invalid("invalid view identity")
        if type(view.edges) is not tuple or len(view.edges) > MAX_VIEW_EDGES:
            raise _Invalid("edge bound")
        if type(view.slots) is not tuple or len(view.slots) > MAX_VIEW_SLOTS:
            raise _Invalid("slot bound")
        self.edges = {}
        self.slots = {}
        by_key = {}
        for e in view.edges:
            meter.charge()
            if not all(_name(x) for x in (e.id, e.subject, e.predicate, e.object,
                                         e.context, e.source, e.version, e.scope_version)):
                raise _Invalid("invalid edge identity")
            if e.id in self.edges or e.context != view.context or e.version != view.generation or e.scope_version != view.scope_version:
                raise _Invalid("duplicate or stale edge")
            if type(e.polarity) is not int or e.polarity != 1 or e.status != "observation" or type(e.functional) is not bool:
                raise _Invalid("unqualified edge")
            self.edges[e.id] = e
            by_key.setdefault(SlotKey(e.subject, e.predicate), []).append(e.id)
        seen = set()
        for s in view.slots:
            meter.charge()
            if not _name(s.subject) or not _name(s.predicate) or type(s.functional) is not bool:
                raise _Invalid("invalid slot identity")
            k = SlotKey(s.subject, s.predicate)
            if k in self.slots or s.status not in ("observed", "missing", "conflict", "truncated"):
                raise _Invalid("duplicate or invalid slot")
            if type(s.edge_ids) is not tuple or len(s.edge_ids) > MAX_VIEW_EDGES:
                raise _Invalid("slot receipt bound")
            meter.charge(len(s.edge_ids))
            if not all(_name(x) for x in s.edge_ids):
                raise _Invalid("invalid slot receipt identity")
            ids = set(s.edge_ids)
            if len(ids) != len(s.edge_ids) or ids != set(by_key.get(k, ())):
                raise _Invalid("incomplete slot receipt set")
            if ids & seen:
                raise _Invalid("shared slot receipt")
            seen |= ids
            rows = tuple(self.edges[x] for x in sorted(ids))
            if any(e.functional != s.functional for e in rows):
                raise _Invalid("functional policy mismatch")
            objs = {e.object for e in rows}
            if s.status in ("truncated", "missing") and rows:
                raise _Invalid("partial or false missing slot")
            if s.status == "observed" and (not rows or (s.functional and len(objs) > 1)):
                raise _Invalid("false observed status")
            if s.status == "conflict" and (not s.functional or len(objs) <= 1):
                raise _Invalid("false conflict status")
            self.slots[k] = (s, rows)
        if seen != set(self.edges):
            raise _Invalid("orphaned edge")

    def get(self, k, meter):
        meter.charge()
        return self.slots.get(k)

    def hops(self, s, rows, meter):
        grouped = {}
        for e in rows:
            meter.charge()
            grouped.setdefault(e.object, []).append(Receipt(e.id, e.source, e.version,
                                                           e.scope_version))
        return tuple(Hop(s.subject, s.predicate, obj, tuple(grouped[obj]))
                     for obj in sorted(grouped))


def reason(view: ViewLike, query: Query, rules: tuple[Rule, ...] = (), *,
           current_owner: str, current_generation: str,
           current_scope_version: str, budget: int = 4096,
           current_law_versions: Mapping[str, str] | None = None,
           force_rules: bool = False, shared_prefix: bool = False) -> ReasonResult:
    """Evaluate direct evidence first, then explicit finite chain rules.

    `current_*` must be sourced from a live HKB authority, not a stale view.
    Caller must independently verify `view_digest` before relying on receipts.
    An observed conclusion is returned as direct fact, not a proof of all
    possible derived values. Set force_rules to evaluate competing laws even
    when a direct observation exists (law proof and observed fact are distinct).
    Inference conservatively refuses encountered conflicts, and remains
    hypothetical when any required slot is unresolved. A derived result is
    only conditional on the supplied rule; this function never certifies law
    training, independence, or HKB's own supported status.
    """
    rules = _check_request(query, rules)
    meter = _Meter(budget)
    if type(force_rules) is not bool or type(shared_prefix) is not bool:
        raise ValueError("operator mode must be bool")
    rule_digest = _digest((_rule_digest(rules), force_rules, shared_prefix))
    view_digest = view.view_digest if (len(view.edges) <= MAX_VIEW_EDGES and
                                        len(view.slots) <= MAX_VIEW_SLOTS) else "over_bound"
    unresolved = set()
    conflicts = set()
    witnesses = {}
    observed = {}

    def result(status, why, complete=False, selected=None):
        source = witnesses if selected is None else selected
        return ReasonResult(status, why, query, *_stamp(view), view_digest,
                            rule_digest, tuple(source[obj] for obj in sorted(source)),
                            tuple(sorted(unresolved)), tuple(sorted(conflicts)),
                            meter.work, complete)

    if (view.owner != current_owner or view.generation != current_generation
            or view.scope_version != current_scope_version):
        return result("refused", "stale_or_wrong_owner")
    try:
        index = _Index(view, meter)
        head = SlotKey(query.subject, query.predicate)
        slot = index.get(head, meter)
        if slot is None or slot[0].status == "truncated":
            unresolved.add(head)
        elif slot[0].status == "conflict":
            conflicts.add(head)
            return result("refused", "conflicting_conclusion")
        elif slot[0].status == "observed":
            # A positive HKB observation, tied to every supporting receipt.
            for h in index.hops(*slot, meter):
                observed[h.object] = Witness(h.object, None, (h,))
            direct = {obj: w for obj, w in observed.items()
                      if query.object is None or query.object == obj}
            if not force_rules:
                if direct:
                    return result("fact", "direct_observation", True, direct)
                if slot[0].functional:
                    return result("refused", "different_functional_observation", True)

        # Reuse only common exact rule prefixes within this one query/version.
        # Never reuse an inference across a HKB generation or context boundary.
        # Guards apply to rule activation but don't alter the body's reachability.
        # Counting and cache accesses are charged; large unique frontiers are
        # not retained, and one-rule direct/structural queries pay no cache cost.
        relevant = tuple(r for r in rules if r.conclusion == query.predicate)
        prefixes = Counter()
        if shared_prefix and len(relevant) > 1:
            for r in relevant:
                for depth in range(1, len(r.chain)+1):
                    meter.charge()
                    prefixes[r.chain[:depth]] += 1
        cache = {}
        cached_states = 0
        # Frontier is a product graph of entity and fixed rule-chain position.
        # Per-depth dedup is exact for reachability under these local predicates;
        # keep one deterministic proof per endpoint (not all possible proofs).
        for rule in rules:
            meter.charge()
            if rule.conclusion != query.predicate:
                continue
            for scope, pin in rule.fit_versions:
                meter.charge()
                if current_law_versions is None or current_law_versions.get(scope) != pin:
                    return result("refused", "stale_or_unverified_law", selected={})
            guards = ()
            if rule.guard is not None:
                predicate, value = rule.guard
                k = SlotKey(query.subject, predicate)
                entry = index.get(k, meter)
                if entry is None or entry[0].status == "truncated":
                    unresolved.add(k)
                    continue
                if not entry[0].functional:
                    return result("refused", "nonfunctional_guard", selected={})
                if entry[0].status == "conflict":
                    conflicts.add(k)
                    continue
                if entry[0].status == "missing":
                    continue
                guards = tuple(h for h in index.hops(*entry, meter) if h.object == value)
                if not guards:
                    continue  # inactive rule
            frontier = {query.subject: ()}
            for depth, predicate in enumerate(rule.chain, 1):
                prefix = rule.chain[:depth]
                shared = prefixes[prefix] > 1
                if shared:
                    meter.charge()
                    if prefix in cache:
                        frontier = cache[prefix]
                        if not frontier:
                            break
                        continue
                nxt = {}
                for subject in sorted(frontier):
                    k = SlotKey(subject, predicate)
                    entry = index.get(k, meter)
                    if entry is None or entry[0].status == "truncated":
                        unresolved.add(k)
                        continue
                    if entry[0].status == "conflict":
                        conflicts.add(k)
                        continue
                    if entry[0].status == "missing":
                        continue
                    for hop in index.hops(*entry, meter):
                        meter.charge()
                        if hop.object not in nxt:
                            nxt[hop.object] = (*frontier[subject], hop)
                frontier = nxt
                if shared and cached_states + len(frontier) <= MAX_PREFIX_STATES:
                    meter.charge()
                    cache[prefix] = frontier
                    cached_states += len(frontier)
                if not frontier:
                    break
            for obj in sorted(frontier):
                meter.charge()
                if frontier[obj] and obj not in witnesses:
                    witnesses[obj] = Witness(obj, rule.id, frontier[obj], guards)

        # Multiple derived endpoints are contradictory only for declared
        # functional output roles. A requested endpoint must not hide another.
        functional = slot is not None and slot[0].functional
        chosen = {obj: w for obj, w in witnesses.items()
                  if query.object is None or query.object == obj}
        if functional and (len(witnesses) > 1 or (observed and set(witnesses) - set(observed))):
            conflicts.add(head)
        if conflicts:
            return result("refused", "conflicting_derivation", selected=chosen)
        if unresolved:
            return result("hypothesis", "open_or_truncated_slot", selected=chosen)
        if chosen:
            return result("derived", "conditional_closed_rule_witness", True, chosen)
        return result("unknown", "no_qualified_witness", True, chosen)
    except _Exhausted:
        # Retain trace only as provisional; no authority or positive result.
        return result("budget_exhausted", "work_limit")
    except (_Invalid, AttributeError) as e:
        return result("refused", str(e), selected={})


def verify(view: ViewLike, expected: ReasonResult, rules: tuple[Rule, ...], *,
           current_owner: str, current_generation: str,
           current_scope_version: str, budget: int,
           current_law_versions: Mapping[str, str] | None = None,
           force_rules: bool = False, shared_prefix: bool = False) -> bool:
    """Replay semantic certificate. Live view validation is caller's duty."""
    fresh = reason(view, expected.query, rules, current_owner=current_owner,
                   current_generation=current_generation,
                   current_scope_version=current_scope_version, budget=budget,
                   current_law_versions=current_law_versions, force_rules=force_rules,
                   shared_prefix=shared_prefix)
    return fresh == expected and fresh.certificate == expected.certificate


def reason_recurrently(view: ViewLike, query: Query, rules: tuple[Rule, ...], *,
                       current_owner: str, current_generation: str,
                       current_scope_version: str, budget: int,
                       expand: Callable[[ViewLike, tuple[SlotKey, ...], int], Expansion],
                       max_rounds: int = 4,
                       current_law_versions: Mapping[str, str] | None = None,
                       force_rules: bool = False, shared_prefix: bool = False) -> RecurrentResult:
    """Request unresolved exact slots from a read-only extractor, then revise.

    Expansion receives the remaining logical budget and must report measured
    nonnegative cost. The callback is trusted to honor its own extraction
    budget and validate the HKB's live view. A changed owner/generation/scope
    ends the session rather than mixing revisions. Each subsequent view must
    preserve prior complete slot evidence. No repeated digest or missing-set
    can consume an unbounded loop; rounds and cumulative work are capped.
    """
    if type(max_rounds) is not int or not 1 <= max_rounds <= MAX_ROUNDS:
        raise ValueError("invalid round budget")
    meter = _Meter(budget)
    trace = []
    extraction = 0
    seen = set()
    stop = "round_limit"
    start = _stamp(view)
    for round_index in range(max_rounds):
        r = reason(view, query, rules, current_owner=current_owner,
                   current_generation=current_generation,
                   current_scope_version=current_scope_version,
                   budget=meter.budget - meter.work,
                   current_law_versions=current_law_versions, force_rules=force_rules,
                   shared_prefix=shared_prefix)
        meter.charge(r.work)
        trace.append(r)
        if r.status != "hypothesis" or not r.unresolved:
            stop = r.status
            break
        if round_index + 1 == max_rounds:
            break
        if meter.work >= meter.budget:
            stop = "work_limit"
            break
        state = (view.view_digest, r.unresolved)
        if state in seen:
            stop = "no_progress"
            break
        seen.add(state)
        extension = expand(view, r.unresolved, meter.budget - meter.work)
        if not isinstance(extension, Expansion) or type(extension.work) is not int or extension.work < 0:
            raise ValueError("invalid expansion receipt")
        if extension.work > meter.budget - meter.work:
            raise ValueError("extraction exceeded declared budget")
        meter.charge(extension.work)
        extraction += extension.work
        if extension.stop is not None:
            stop = extension.stop
            break
        new = extension.view
        if _stamp(new) != start:
            stop = "snapshot_changed"
            break
        if new.view_digest == view.view_digest:
            stop = "no_progress"
            break
        try:
            # Charge validation of both views; closed slots cannot change or
            # disappear within the same snapshot. No hidden correction here.
            previous = _Index(view, meter)
            current = _Index(new, meter)
            for k, (s, edges) in previous.slots.items():
                meter.charge()
                if s.status != "truncated" and current.slots.get(k) != (s, edges):
                    raise _Invalid("closed_slot_changed")
        except _Exhausted:
            stop = "work_limit"
            break
        except _Invalid:
            stop = "inconsistent_expansion"
            break
        view = new
    return RecurrentResult(trace[-1], tuple(trace), extraction, meter.work, stop)


@dataclass(frozen=True)
class HKBExtensionReceipt:
    targets: tuple[SlotKey, ...]
    status: str
    extraction_work: int
    verification_work: int
    view_digest: str


@dataclass(frozen=True)
class HKBRecurrentResult:
    """Live HKB adapter receipt; no authority to write or physically execute."""
    reason: RecurrentResult | None
    view: ViewLike
    stop: str
    initial_verification_work: int
    type_check_work: int
    work: int
    extensions: tuple[HKBExtensionReceipt, ...] = ()
    execution_permitted: bool = False


def reason_recurrently_hkb(world, view, query: Query, laws: tuple, *, owner: str,
                           verification_budget, extension_budget, budget: int,
                           max_rounds: int = 4, force_rules: bool | None = None,
                           shared_prefix: bool = False) -> HKBRecurrentResult:
    """Validate actual HKB Map scope/typing and request only missing slots.

    This is still a detached read path, not HKB learning or native transport.
    A conditional result does not certify training or independent support of a
    law. Call HKB's own inspect/read when that stronger authority is required.
    `world` must be the current immutable Map supplied by its actual owner.

    One cumulative *logical* budget includes reasoner's metered operations,
    actual lookup/row/role/schema verification and incremental extraction
    counters, plus declared type-check cost. Every expansion receives the
    actual remaining pooled cap, and the extractor jointly meters its prior
    verification and new slot reads. Hashing, Python bookkeeping and wall time
    are not equated with these logical units. Initial graph extraction (if
    already performed by caller) has its own receipt, not hidden here.
    """
    from .extraction import (ExtractionBudget, extend_view, verify_current_view)

    meter = _Meter(budget)
    if not isinstance(verification_budget, ExtractionBudget) or not isinstance(extension_budget, ExtractionBudget):
        raise ValueError("explicit verification and extension budgets required")
    if type(laws) is not tuple or len(laws) > MAX_RULES:
        raise ValueError("bounded HKB law tuple required")
    if force_rules is None:
        force_rules = bool(laws)
    if type(force_rules) is not bool:
        raise ValueError("force_rules must be bool or None")
    _check_request(query, ())
    if type(max_rounds) is not int or not 1 <= max_rounds <= MAX_ROUNDS:
        raise ValueError("invalid round budget")
    checks = 0
    initial_work = 0
    receipts = []

    def stopped(why):
        return HKBRecurrentResult(None, view, why, initial_work, checks, meter.work,
                                  tuple(receipts))

    # Query roles and endpoint types are checked by the actual HKB schema.
    try:
        meter.charge(2 + int(query.object is not None))
        checks = meter.work
        role = world.schema.get(query.predicate)
        if (role is None or world.entities.get(query.subject) != role.domain or
                (query.object is not None and world.entities.get(query.object) != role.target)):
            return stopped("ill_typed_request")
        rules = []
        for law in laws:
            if law.head != query.predicate:
                return stopped("wrong_law_head")
            # HKB Law.path has depth <=4. Charge declared schema validation
            # before calling Map.check, including optional guard/value check.
            if type(law.path) is not tuple or not 1 <= len(law.path) <= MAX_DEPTH:
                return stopped("ill_typed_law")
            meter.charge(2 + len(law.path) + (2 if law.guard is not None else 0))
            checks = meter.work
            rules.append(Rule.from_hkb(world, law, query.subject))
        rules = _check_request(query, tuple(rules))
    except _Exhausted:
        return stopped("type_check_budget")
    except (AttributeError, KeyError, TypeError, ValueError):
        return stopped("ill_typed_law")

    if len(view.edges) > MAX_VIEW_EDGES or len(view.slots) > MAX_VIEW_SLOTS:
        return stopped("proof_view_bound")
    initial_budget = replace(verification_budget,max_work_units=min(
        verification_budget.max_work_units,meter.budget-meter.work))
    current = verify_current_view(world, view, initial_budget, owner=owner)
    initial_work = current.work_units
    meter.charge(initial_work)
    if not current.ok:
        return stopped("initial_view_" + current.reason)

    views = {view.view_digest: view}

    def expand(old, missing, remaining):
        x = extend_view(world, old, tuple((k.subject, k.predicate) for k in missing),
                        extension_budget, owner=owner,
                        verification_budget=verification_budget,
                        max_total_work_units=remaining)
        v = x.verification.work_units
        e = x.cost.work_units
        if e + v > remaining:
            raise ValueError("extractor violated combined logical work cap")
        receipts.append(HKBExtensionReceipt(missing, x.status, e, v,
                                             x.view.view_digest))
        views[x.view.view_digest] = x.view
        if x.status == "refused":
            return Expansion(old, e+v, "extension_refused")
        if x.view.view_digest == old.view_digest:
            return Expansion(old, e+v, "no_progress_" + x.status)
        return Expansion(x.view, e+v)

    trace = reason_recurrently(view, query, rules, current_owner=owner,
                               current_generation=world.version,
                               current_scope_version=world.scope_versions.get(view.context, ""),
                               current_law_versions=world.scope_versions,
                               budget=meter.budget-meter.work, expand=expand,
                               max_rounds=max_rounds, force_rules=force_rules,
                               shared_prefix=shared_prefix)
    meter.charge(trace.work)
    final_view = views[trace.final.view_digest]
    return HKBRecurrentResult(trace, final_view, trace.stop, initial_work,
                              checks, meter.work, tuple(receipts))
