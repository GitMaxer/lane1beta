"""A bounded fact compatibility graph over a current immutable HKB Map.

This is query-local structural evidence, not a second store or true-world proof.
Edges mean *documented local compatibility under the declared typed schema*:
identical propositions, or a directed typed join co-observed by the same source.
Different sources/roles with no explicit joint observation remain unknown.
Functional clashes are hard forbidden pairs irrespective of shared provenance.
The output never establishes that a proposition or a law is true.
"""
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable

from .operators import CompatibilityGraph, MAX_VERTICES


@dataclass(frozen=True)
class PairReceipt:
    left: str
    right: str
    relation: str


@dataclass(frozen=True)
class FactGraph:
    graph: CompatibilityGraph | None
    version: str
    scope: str
    scope_version: str
    pair_receipts: tuple[PairReceipt, ...]
    work: int
    budget: int
    complete: bool
    build_receipt: Any = None


@dataclass(frozen=True)
class PairClassification:
    ids: tuple[str, ...]
    compatible: tuple[tuple[str,str], ...]
    forbidden: tuple[tuple[str,str], ...]
    version: str
    scope: str
    scope_version: str
    pair_receipts: tuple[PairReceipt, ...]
    work: int
    budget: int
    complete: bool


def _text(x):
    if type(x) is not str or not x.strip():
        raise ValueError('nonempty identifier required')
    return x


def _pair(a, b, schema):
    if (a.scope, a.subject, a.role) == (b.scope, b.subject, b.role):
        if a.obj == b.obj:
            # Repeated observation is not necessarily independent evidence.
            return 'same_proposition'
        if schema[a.role].functional:
            return 'functional_conflict'
    # Co-observed typed joins or shared subject give local structural
    # compatibility, not a verified cross-source causal inference.
    if a.source == b.source:
        if ((a.obj == b.subject and schema[a.role].target == schema[b.role].domain)
                or (b.obj == a.subject and schema[b.role].target == schema[a.role].domain)):
            return 'coobserved_typed_join'
        if a.subject == b.subject:
            return 'coobserved_subject'
    return 'unknown'


def classify_fact_pairs(world: Any, *, scope: str, version: str, scope_version: str,
                        keys: Iterable[str], budget: int) -> PairClassification:
    """Use at most budget deterministic record-read + pair-check units.

    HKB Map construction and its immutable indexes belong to HKB. Only the
    supplied query-local record IDs are inspected. On insufficient budget to
    authenticate all requested IDs, refuse instead of emitting a partial graph.
    Unknown pairs after budget exhaustion could hide hard conflicts: return no
    executable graph rather than permit relaxed search on an unclassified pair.
    """
    _text(scope); _text(version); _text(scope_version)
    if type(budget) is not int or budget < 0:
        raise ValueError('nonnegative integer budget required')
    if world.version != version or world.scope_versions.get(scope) != scope_version:
        raise ValueError('stale or absent HKB snapshot')
    ids = []
    for key in keys:
        ids.append(_text(key))
        if len(ids) > MAX_VERTICES:
            raise ValueError('query-local extraction cap exceeded')
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate HKB record reference')
    if len(ids) > budget:
        raise ValueError('budget cannot authenticate record references')
    # Canonical ordering independent of input sequence.
    ids = tuple(sorted(ids))
    rows = []
    for key in ids:
        f = world.records.get(key)
        if f is None or f.key != key or f.scope != scope or f.origin != 'observation':
            raise ValueError('missing, foreign, or non-observation fact')
        role = world.schema.get(f.role)
        if (role is None or world.entities.get(f.subject) != role.domain
                or world.entities.get(f.obj) != role.target):
            raise ValueError('ill-typed current HKB fact')
        rows.append(f)
    work = len(rows)
    yes, no, receipts = [], [], []
    complete = True
    for a, b in combinations(rows, 2):
        if work == budget:
            complete = False
            break
        work += 1
        rel = _pair(a, b, world.schema)
        receipts.append(PairReceipt(a.key, b.key, rel))
        if rel == 'functional_conflict':
            no.append((a.key, b.key))
        elif rel != 'unknown':
            yes.append((a.key,b.key))
    if world.version != version or world.scope_versions.get(scope) != scope_version:
        raise ValueError('HKB changed during graph extraction')
    return PairClassification(ids,tuple(yes),tuple(no),version,scope,scope_version,
                              tuple(receipts),work,budget,complete)


def fact_graph(world: Any, *, scope: str, version: str, scope_version: str,
               keys: Iterable[str], budget: int, build_budget: int|None=None,
               constructor: str='original') -> FactGraph:
    """Classify once; optionally precharge the independently validated constructor.

    The legacy form meters record/pair classification but not constructor work.
    Explicit build_budget uses the separate granular graph builder receipt;
    classification is identical and the original validating graph constructor
    is retained. A partial build never exposes an executable graph.
    """
    if constructor not in ('original','selected') or constructor=='selected' and build_budget is None:
        raise ValueError('metered constructor choice required')
    p=classify_fact_pairs(world,scope=scope,version=version,scope_version=scope_version,
                          keys=keys,budget=budget)
    graph=None;receipt=None;complete=p.complete
    if complete:
        if build_budget is None:
            graph=CompatibilityGraph.from_edges(p.ids,p.compatible,p.forbidden)
        else:
            if constructor=='selected':
                from .constructor_selector import build_selected_from_explicit_pairs
                receipt=build_selected_from_explicit_pairs(p.ids,p.compatible,p.forbidden,budget=build_budget)
            else:
                from .graph_builder import build_from_explicit_pairs
                receipt=build_from_explicit_pairs(p.ids,p.compatible,p.forbidden,budget=build_budget)
            graph=receipt.graph;complete=receipt.ok
    if world.version!=version or world.scope_versions.get(scope)!=scope_version:
        raise ValueError('HKB changed during graph construction')
    return FactGraph(graph,version,scope,scope_version,p.pair_receipts,p.work,p.budget,complete,receipt)


def qualified_fact_graph(world, view, extraction_budget, *, owner: str,
                         pair_budget: int,build_budget:int|None=None,constructor:str='original'):
    """Closed-view graph for reasoning; recheck every admitted slot first.

    Return (graph_build, verification_receipt). The receipt records separate
    index lookups and row inspections; pair_budget is not a physiological cost.
    Caller must include both phases when comparing end-to-end budgets.
    """
    from .extraction import verify_current_view
    if not view.complete:
        raise ValueError('incomplete extracted view cannot authorize graph search')
    verification = verify_current_view(world, view, extraction_budget, owner=owner)
    if not verification.ok:
        raise ValueError(f'current HKB view refused: {verification.reason}')
    # Full slot closure verified, including alternative conflicting facts.
    result = fact_graph(world, scope=view.context, version=view.generation,
                        scope_version=view.scope_version,
                        keys=(edge.id for edge in view.edges), budget=pair_budget,build_budget=build_budget,constructor=constructor)
    return result, verification
