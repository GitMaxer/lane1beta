"""Bounded combinatorial operators for an explicit fact-compatibility graph.

No HKB ownership, geometry generation, writes, or semantic truth assertions.
An edge denotes externally verified compatibility, not mere vector proximity.
Nonedges are unresolved; explicit forbidden pairs can never enter a witness.
All outputs are structural certificates/hypotheses, NOT facts or semantic proofs.

The search budget is deterministic *charged work*, not measured runtime/ATP:
each visited scalar/branch costs one unit and each bitset primitive costs at
least ceil(n/64) units. Validation, graph construction, output materialization
and final witness verification are separate caller-visible costs, bounded by
MAX_VERTICES and the maximal-clique output cap. Equal budget compares the
defined search work only; use measured total time for end-to-end comparisons.

Algorithms: pivot BK with optional degeneracy order (ELS-inspired, not claiming
their specialized subgraph complexity); greedy-color branch-and-bound
(MCQ/MCS-inspired, not the published implementations); hereditary k-plex;
nonhereditary minimum-degree quasi-clique (not FastQC).
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
from operator import index
from typing import Iterable, Iterator

MAX_VERTICES = 512
MAX_OUTPUT = 4096


def _integer(value: int, name: str, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name}: bool is not an integer")
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"{name}: integer required") from exc
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name}: out of range")
    return value


def _bits(mask: int) -> Iterator[int]:
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


@dataclass(frozen=True)
class CompatibilityGraph:
    """Immutable bounded query-local handle graph; no underlying fact payloads."""

    ids: tuple[str, ...]
    rows: tuple[int, ...]
    forbidden: tuple[int, ...]

    def __post_init__(self) -> None:
        # Defensive checks also cover direct construction, not only from_edges.
        if not (isinstance(self.ids, tuple) and isinstance(self.rows, tuple)
                and isinstance(self.forbidden, tuple)):
            raise ValueError("immutable tuples required")
        n = len(self.ids)
        if n > MAX_VERTICES or len(self.rows) != n or len(self.forbidden) != n:
            raise ValueError("invalid graph size")
        if any(not isinstance(x, str) or not x for x in self.ids) or len(set(self.ids)) != n:
            raise ValueError("unique nonempty fact ids required")
        limit = (1 << n) - 1
        for i, (row, forbidden) in enumerate(zip(self.rows, self.forbidden)):
            if (type(row) is not int or type(forbidden) is not int
                    or row < 0 or forbidden < 0 or (row | forbidden) & ~limit
                    or (row | forbidden) & (1 << i) or row & forbidden):
                raise ValueError("invalid compatibility/forbidden adjacency")
        for i, (row, forbidden) in enumerate(zip(self.rows, self.forbidden)):
            for j in _bits(row):
                if not self.rows[j] & (1 << i):
                    raise ValueError("asymmetric compatibility")
            for j in _bits(forbidden):
                if not self.forbidden[j] & (1 << i):
                    raise ValueError("asymmetric forbidden pair")

    @classmethod
    def from_edges(cls, ids: Iterable[str],
                   compatible_edges: Iterable[tuple[str, str]],
                   forbidden_edges: Iterable[tuple[str, str]] = ()) -> CompatibilityGraph:
        # Stop unbounded vertex iterables after max + 1 elements.
        vs = []
        for v in ids:
            vs.append(v)
            if len(vs) > MAX_VERTICES:
                raise ValueError("graph exceeds extraction cap")
        if any(not isinstance(v, str) or not v for v in vs) or len(set(vs)) != len(vs):
            raise ValueError("unique nonempty fact ids required")
        lookup = {v: i for i, v in enumerate(vs)}

        def build(edges: Iterable[tuple[str, str]]) -> tuple[int, ...]:
            rows = [0] * len(vs)
            # Duplicate edges do not create work amplification beyond a fixed
            # cap. The caller should canonicalize its extracted evidence.
            limit = len(vs) * max(0, len(vs)-1)
            for count, (left, right) in enumerate(edges, 1):
                if count > limit:
                    raise ValueError("edge input exceeds bounded graph")
                if left not in lookup or right not in lookup or left == right:
                    raise ValueError("invalid edge endpoint or self loop")
                a, b = lookup[left], lookup[right]
                rows[a] |= 1 << b
                rows[b] |= 1 << a
            return tuple(rows)

        return cls(tuple(vs), build(compatible_edges), build(forbidden_edges))

    @property
    def size(self) -> int:
        return len(self.ids)

    @property
    def all_vertices(self) -> int:
        return (1 << self.size) - 1


@dataclass(frozen=True)
class SearchResult:
    operator: str
    witness: tuple[str, ...]
    status: str
    work: int
    budget: int
    upper_bound: int
    missing_pairs: tuple[tuple[str, str], ...] = ()
    # Always structural; relaxed output cannot promote a semantic proof.
    epistemic_kind: str = "compatibility_witness"

    @property
    def complete(self) -> bool:
        return self.status == "complete"

    @property
    def certified_maximum(self) -> bool:
        # Only completion of the local combinatorial search, NOT semantic truth.
        return self.complete and len(self.witness) == self.upper_bound


@dataclass(frozen=True)
class EnumerationResult:
    operator: str
    witnesses: tuple[tuple[str, ...], ...]
    status: str
    work: int
    budget: int

    @property
    def complete(self) -> bool:
        return self.status == "complete"


class _Exhausted(Exception):
    pass


class _OutputLimit(Exception):
    pass


class _Meter:
    def __init__(self, budget: int, n: int):
        self.budget = _integer(budget, "budget", 0)
        self.work = 0
        self.words = max(1, (n + 63) // 64)

    def pay(self, scalar: int = 0, bitops: int = 0) -> None:
        cost = scalar + bitops * self.words
        if self.work + cost > self.budget:
            raise _Exhausted
        self.work += cost


def _witness_ids(graph: CompatibilityGraph, mask: int) -> tuple[str, ...]:
    return tuple(graph.ids[i] for i in _bits(mask))


def _missing(graph: CompatibilityGraph, mask: int) -> tuple[tuple[str, str], ...]:
    pairs = []
    for i in _bits(mask):
        if graph.forbidden[i] & mask:
            raise AssertionError("hard contradiction in emitted witness")
        higher = mask & ~((1 << (i + 1)) - 1)
        for j in _bits(higher & ~graph.rows[i]):
            pairs.append((graph.ids[i], graph.ids[j]))
    return tuple(pairs)


def max_clique(graph: CompatibilityGraph, budget: int, *, coloring: bool = True,
               seed_greedy: bool = True) -> SearchResult:
    """Exact maximum clique when complete; otherwise a feasible lower bound.

    The uncolored branch-and-bound (coloring=False) is a static exact baseline.
    Both methods use the same search budget and deterministic vertex ordering.
    A cheap, budgeted greedy seed (shared by both) improves the anytime
    lower bound without pretending to certify optimality.
    """
    meter = _Meter(budget, graph.size)
    rows = graph.rows
    best = 1 if graph.size else 0
    best_size = best.bit_count()

    def improve(r: int, size: int) -> None:
        nonlocal best, best_size
        if size > best_size:
            best, best_size = r, size

    def order(p: int) -> tuple[list[int], list[int]]:
        # Stable induced degree order is shared by both algorithms. All scalar
        # and bounded bitset operations (including the sort estimate) charged.
        candidates = []
        for v in _bits(p):
            meter.pay(2, 4)
            candidates.append(((rows[v] & p).bit_count(), -v, v))
        meter.pay(len(candidates) * max(1, len(candidates).bit_length()))
        vertices = [v for _, _, v in sorted(candidates)]
        if not coloring:
            return vertices, list(range(1, len(vertices) + 1))
        # Greedy coloring builds independent color classes. The accumulated
        # color count bounds the size of any clique in each emitted prefix.
        remain = p
        ordered: list[int] = []
        bounds: list[int] = []
        color = 0
        while remain:
            meter.pay(1, 1)
            color += 1
            available = remain
            for v in reversed(vertices):
                meter.pay(1, 1)
                bit = 1 << v
                if available & bit:
                    meter.pay(1, 4)
                    remain ^= bit
                    available &= ~bit & ~rows[v]
                    ordered.append(v)
                    bounds.append(color)
                if not available:
                    break
        return ordered, bounds

    def expand(r: int, rsize: int, p: int) -> None:
        meter.pay(1, 1)
        if rsize + p.bit_count() <= best_size:
            return
        vertices, bounds = order(p)
        for v, bound in zip(reversed(vertices), reversed(bounds)):
            meter.pay(1, 2)
            if rsize + bound <= best_size:
                return
            bit = 1 << v
            if not p & bit:
                continue
            next_r = r | bit
            next_size = rsize + 1
            improve(next_r, next_size)
            meter.pay(1, 2)
            child = p & rows[v]
            if child:
                expand(next_r, next_size, child)
            p ^= bit

    status = "complete"
    # Empty/singleton graph solved without a search.
    if graph.size > 1:
        try:
            if seed_greedy:
                # A deterministic feasible incumbent before expensive ordering.
                # Any interruption retains the last valid prefix.
                p, r, size = graph.all_vertices, 0, 0
                while p:
                    meter.pay(1, 5)
                    bit = p & -p
                    v = bit.bit_length() - 1
                    r |= bit
                    p &= rows[v]
                    size += 1
                    improve(r, size)
            expand(0, 0, graph.all_vertices)
        except _Exhausted:
            status = "budget_exhausted"
    missing = _missing(graph, best)
    if missing:
        raise AssertionError("nonclique witness")
    return SearchResult("max_clique_color" if coloring else "max_clique_uncolored",
                        _witness_ids(graph, best), status, meter.work, meter.budget,
                        best_size if status == "complete" else graph.size)


def maximal_cliques(graph: CompatibilityGraph, budget: int, *,
                    degeneracy: bool = True, output_limit: int = MAX_OUTPUT,
                    pivoting: bool = True) -> EnumerationResult:
    """Enumerate maximal (not necessarily largest) cliques with explicit cutoff."""
    meter = _Meter(budget, graph.size)
    output_limit = _integer(output_limit, "output_limit", 1, MAX_OUTPUT)
    masks: list[int] = []
    rows = graph.rows

    def bk(r: int, p: int, x: int):
        meter.pay(1, 1)
        if not p and not x:
            if len(masks) >= output_limit:
                raise _OutputLimit
            masks.append(r)
            return
        candidates = p
        if pivoting and (p | x):
            meter.pay(1, 1)
            pivot = -1
            highest = -1
            for v in _bits(p | x):
                meter.pay(1, 4)
                d = (rows[v] & p).bit_count()
                if d > highest:
                    highest, pivot = d, v
            meter.pay(0, 1)
            candidates = p & ~rows[pivot]
        for v in _bits(candidates):
            meter.pay(1, 7)
            bit = 1 << v
            bk(r | bit, p & rows[v], x & rows[v])
            p ^= bit
            x |= bit

    def degree_order() -> list[int]:
        # Deterministic lazy min-degree heap; stale entries discarded. This
        # gives O((n+m) log(n+m)) heap work instead of quadratic rescans.
        # It is not the linear-time bucket subroutine in ELS.
        remaining = graph.all_vertices
        degrees = []
        heap: list[tuple[int, int]] = []
        heap_cost = max(1, (graph.size * (graph.size+1)).bit_length())
        for v in range(graph.size):
            meter.pay(1 + heap_cost, 1)
            degree = rows[v].bit_count()
            degrees.append(degree)
            heapq.heappush(heap, (degree, v))
        ordered = []
        while remaining:
            meter.pay(1 + heap_cost, 1)
            degree, v = heapq.heappop(heap)
            bit = 1 << v
            if not remaining & bit or degree != degrees[v]:
                continue
            meter.pay(1, 2)
            ordered.append(v)
            remaining ^= bit
            for u in _bits(rows[v] & remaining):
                meter.pay(2 + heap_cost, 3)
                degrees[u] -= 1
                heapq.heappush(heap, (degrees[u], u))
        return ordered

    status = "complete"
    try:
        if degeneracy and graph.size:
            remaining = graph.all_vertices
            earlier = 0
            for v in degree_order():
                meter.pay(1, 5)
                bit = 1 << v
                remaining ^= bit
                bk(bit, rows[v] & remaining, rows[v] & earlier)
                earlier |= bit
        else:
            bk(0, graph.all_vertices, 0)
    except _Exhausted:
        status = "budget_exhausted"
    except _OutputLimit:
        status = "output_limit"
    for mask in masks:
        if _missing(graph, mask):
            raise AssertionError("nonclique witness")
    return EnumerationResult(f"bk{'_degeneracy' if degeneracy else ''}{'_pivot' if pivoting else ''}",
                             tuple(_witness_ids(graph, m) for m in masks),
                             status, meter.work, meter.budget)


def _relaxed(graph: CompatibilityGraph, budget: int, *, k: int | None = None,
             gamma: tuple[int, int] | None = None) -> SearchResult:
    meter = _Meter(budget, graph.size)
    rows, forbidden = graph.rows, graph.forbidden
    best = 1 if graph.size else 0
    best_size = best.bit_count()

    def minimum(size: int) -> int:
        if k is not None:
            return max(0, size-k)
        assert gamma is not None
        numerator, denominator = gamma
        return (numerator * (size - 1) + denominator - 1) // denominator

    def qualifies(mask: int, size: int) -> bool:
        threshold = minimum(size)
        for v in _bits(mask):
            meter.pay(1, 4)
            if (rows[v] & mask).bit_count() < threshold:
                return False
        return True

    def feasible_extension(r: int, p: int, size: int) -> bool:
        if size == 0:
            return True
        threshold = minimum(size)
        for v in _bits(r):
            meter.pay(1, 5)
            if (rows[v] & (r | p)).bit_count() < threshold:
                return False
        return True

    def expand(r: int, p: int, rsize: int, known_valid: bool) -> None:
        nonlocal best, best_size
        meter.pay(1, 1)
        if rsize + p.bit_count() <= best_size:
            return
        if rsize > best_size and (known_valid or qualifies(r, rsize)):
            best, best_size = r, rsize
        if not feasible_extension(r, p, rsize):
            return
        while p:
            meter.pay(1, 5)
            if rsize + p.bit_count() <= best_size:
                return
            v = (p & -p).bit_length() - 1
            bit = 1 << v
            p ^= bit
            new = r | bit
            new_size = rsize + 1
            # Contradictions never enter relaxed hypotheses. The selected
            # prefix already excludes any forbidden relation with v.
            child = p & ~forbidden[v]
            # k-plex is hereditary: infeasible prefix cannot be repaired.
            # QC is not hereditary: infeasible prefix can become feasible
            # later; do not prune such prefixes.
            if k is None:
                expand(new, child, new_size, False)
            elif qualifies(new, new_size):
                expand(new, child, new_size, True)

    status = "complete"
    if graph.size > 1:
        try:
            expand(0, graph.all_vertices, 0, True)
        except _Exhausted:
            status = "budget_exhausted"
    missing = _missing(graph, best)
    minimum_degree = min(((rows[v] & best).bit_count() for v in _bits(best)), default=0)
    if best_size and minimum_degree < minimum(best_size):
        raise AssertionError("invalid relaxed witness")
    return SearchResult("max_kplex" if k is not None else "max_quasiclique",
                        _witness_ids(graph, best), status, meter.work, meter.budget,
                        best_size if status == "complete" else graph.size,
                        missing, "hypothesis")


def max_kplex(graph: CompatibilityGraph, budget: int, *, k: int = 2) -> SearchResult:
    """Find largest set where every vertex misses at most k-1 neighbors."""
    k = _integer(k, "k", 1, MAX_VERTICES)
    return _relaxed(graph, budget, k=k)


def max_quasiclique(graph: CompatibilityGraph, budget: int, *,
                    numerator: int = 2, denominator: int = 3) -> SearchResult:
    """Find largest set with min degree >= ceil((num/den)*(|S|-1)).

    Integer rational threshold avoids rounding ambiguity. Search may be
    interrupted; this independent reference does not implement FastQC.
    """
    denominator = _integer(denominator, "denominator", 1, 1_000_000)
    numerator = _integer(numerator, "numerator", 1, denominator)
    return _relaxed(graph, budget, gamma=(numerator, denominator))


def verify_search_result(graph: CompatibilityGraph, result: SearchResult, *,
                         operator: str, budget: int,
                         k: int = 2, numerator: int = 2,
                         denominator: int = 3) -> bool:
    """Independently verify a bounded witness and receipt schema.

    Caller supplies its expected operator and budget (and relaxed parameters)
    rather than trusting result metadata. This uses pairwise index membership,
    not the search's pruning/arithmetic. It checks feasibility, missing pairs,
    conflict exclusion, epistemic class, and completion-bound consistency.
    It cannot prove a reported global optimum without independently solving
    the combinatorial problem. The result is never a semantic proof.
    Complexity O(n²), independent of the search budget.
    """
    if not isinstance(result, SearchResult) or result.operator != operator:
        return False
    if type(budget) is not int or budget < 0 or type(result.budget) is not int:
        return False
    if (result.budget != budget or type(result.work) is not int
            or not 0 <= result.work <= budget or type(result.upper_bound) is not int
            or result.status not in ("complete", "budget_exhausted")):
        return False
    if (type(result.witness) is not tuple or len(result.witness) > graph.size
            or any(not isinstance(v,str) or v not in graph.ids for v in result.witness)
            or len(set(result.witness)) != len(result.witness)):
        return False
    n = len(result.witness)
    if not n <= result.upper_bound <= graph.size:
        return False
    if result.complete and result.upper_bound != n:
        return False
    if not result.complete and result.upper_bound != graph.size:
        return False
    vertex_lookup = {v:i for i,v in enumerate(graph.ids)}
    idx = sorted(vertex_lookup[v] for v in result.witness)
    # The canonical original-id order is part of the receipt.
    if tuple(graph.ids[i] for i in idx) != result.witness:
        return False
    deg = {i:0 for i in idx}
    unknown = []
    for pos,i in enumerate(idx):
        for j in idx[pos + 1:]:
            bit = 2**j
            if graph.forbidden[i] // bit % 2:
                return False
            if graph.rows[i] // bit % 2:
                deg[i] += 1
                deg[j] += 1
            else:
                unknown.append((graph.ids[i],graph.ids[j]))
    if type(result.missing_pairs) is not tuple or tuple(unknown) != result.missing_pairs:
        return False
    if operator in ("max_clique_color","max_clique_uncolored"):
        return not unknown and result.epistemic_kind == "compatibility_witness"
    if result.epistemic_kind != "hypothesis":
        return False
    if operator == "max_kplex":
        if type(k) is not int or not 1 <= k <= MAX_VERTICES:
            return False
        return all(n-1-d <= k-1 for d in deg.values())
    if operator == "max_quasiclique":
        if (type(numerator) is not int or type(denominator) is not int
                or not 1 <= numerator <= denominator <= 1_000_000):
            return False
        return all(denominator*d >= numerator*(n-1) for d in deg.values())
    return False


def verify_enumeration_result(graph: CompatibilityGraph, result: EnumerationResult, *,
                              budget: int, output_limit: int = MAX_OUTPUT,
                              degeneracy: bool = True, pivoting: bool = True) -> bool:
    """Verify every returned clique is unique and maximal in the input graph.

    Does not certify that a 'complete' enumeration omitted no other cliques.
    Complexity O(output_limit * n²), separately bounded from search work.
    """
    if not isinstance(result, EnumerationResult):
        return False
    operator = f"bk{'_degeneracy' if degeneracy else ''}{'_pivot' if pivoting else ''}"
    if (result.operator != operator or type(budget) is not int or budget < 0
            or type(result.budget) is not int or result.budget != budget
            or type(result.work) is not int or not 0 <= result.work <= budget
            or result.status not in ("complete","budget_exhausted","output_limit")
            or type(output_limit) is not int or not 1 <= output_limit <= MAX_OUTPUT
            or type(result.witnesses) is not tuple or len(result.witnesses) > output_limit):
        return False
    if result.status == "output_limit" and len(result.witnesses) != output_limit:
        return False
    lookup = {v:i for i,v in enumerate(graph.ids)}
    seen = set()
    for witness in result.witnesses:
        if (type(witness) is not tuple or len(witness) > graph.size
                or any(not isinstance(v,str) or v not in lookup for v in witness)
                or len(set(witness)) != len(witness) or witness in seen):
            return False
        idx = sorted(lookup[v] for v in witness)
        if tuple(graph.ids[i] for i in idx) != witness:
            return False
        seen.add(witness)
        for pos,i in enumerate(idx):
            for j in idx[pos+1:]:
                if not graph.rows[i] // 2**j % 2:
                    return False
        inside = set(idx)
        for j in range(graph.size):
            if j not in inside and all(graph.rows[j] // 2**i % 2 for i in idx):
                return False
    return True
