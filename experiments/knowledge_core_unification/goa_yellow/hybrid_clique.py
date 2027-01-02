"""Experimental, bounded local bound-operator routing (detached).

The same immutable CompatibilityGraph and work-unit convention as frozen
operators.py, but independent solver. Both static and adaptive modes use
identical greedy seed and safe core pruning; adaptive selection is charged
inside the same whole-search budget. It never trusts a predicted bound;
a selected bound is recomputed exactly on the current candidate set.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from operator import index

try:
    from .operators import CompatibilityGraph, SearchResult, verify_search_result
except ImportError:
    from operators import CompatibilityGraph, SearchResult, verify_search_result

POLICIES = ("always_color", "never_color", "A", "B", "C", "D", "E", "F")


class _Cutoff(Exception):
    pass


class _Work:
    def __init__(self, budget, n):
        if isinstance(budget, bool):
            raise ValueError("integer budget required")
        try:
            self.budget = index(budget)
        except TypeError as e:
            raise ValueError("integer budget required") from e
        if self.budget < 0:
            raise ValueError("nonnegative budget required")
        self.used = 0
        self.words = max(1, (n + 63) // 64)

    def pay(self, scalar=0, bitops=0):
        cost = scalar + self.words * bitops
        if self.used + cost > self.budget:
            raise _Cutoff
        self.used += cost


def _vertices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


@dataclass(frozen=True)
class HybridResult:
    search: SearchResult
    policy: str
    nodes: int
    core_pruned_vertices: int
    core_empty_nodes: int
    color_calls: int
    size_calls: int
    route_work: int
    color_work: int
    core_work: int


def choose_color(policy: str, n: int, degree_sum: int,
                 maximum_degree: int, needed: int) -> bool:
    """Pure predetermined rational feature rules. No result or truth lookup."""
    if policy == "always_color":
        return True
    if policy == "never_color":
        return False
    # Density = sum(degrees) / (n(n-1)); avoid floating thresholds.
    base = n * (n - 1)
    if policy == "A":
        return n >= 8 and 4*degree_sum >= base
    if policy == "B":
        return n >= 12 and 20*degree_sum >= 9*base
    if policy == "C":
        return n >= 12 and (4*degree_sum >= base or 2*needed >= maximum_degree+1)
    if policy == "D":
        return n >= 16 and 10*needed >= 7*(maximum_degree+1)
    if policy == "E":
        return n >= 8 and (2*degree_sum >= base or 2*needed >= n)
    if policy == "F":
        return n >= 8 and maximum_degree+1-needed >= 3 and 10*degree_sum >= 3*base
    raise ValueError("unknown policy")


def hybrid_max_clique(graph: CompatibilityGraph, budget: int,
                      *, policy: str = "C") -> HybridResult:
    if policy not in POLICIES:
        raise ValueError("unknown policy")
    meter = _Work(budget,graph.size)
    rows = graph.rows
    best = 1 if graph.size else 0
    best_size = best.bit_count()
    nodes = core_pruned = core_empty = color_calls = size_calls = 0
    route_work = color_work = core_work = 0

    def improve(r, rsize):
        nonlocal best,best_size
        if rsize > best_size:
            best,best_size = r,rsize

    def core(p, needed):
        """Iterative necessary-degree reduction; stats on the stable remainder."""
        nonlocal core_pruned,core_empty,core_work
        start = meter.used
        try:
            while p:
                meter.pay(1,1)
                n = p.bit_count()
                if n < needed:
                    core_empty += 1
                    return 0,0,0,0
                rejected = 0
                degree_sum = maximum = 0
                for v in _vertices(p):
                    meter.pay(2,4)
                    d = (rows[v] & p).bit_count()
                    degree_sum += d
                    maximum = max(maximum,d)
                    if d + 1 < needed:
                        meter.pay(0,1)
                        rejected |= 1 << v
                if not rejected:
                    return p,n,degree_sum,maximum
                meter.pay(1,2)
                core_pruned += rejected.bit_count()
                p &= ~rejected
            core_empty += 1
            return 0,0,0,0
        finally:
            core_work += meter.used - start

    def color(p):
        """Greedy independent classes; every candidate prefix has color bound."""
        nonlocal color_work
        start = meter.used
        ordered,bounds = [],[]
        remaining = p
        c = 0
        try:
            while remaining:
                meter.pay(1,1)
                c += 1
                available = remaining
                while available:
                    meter.pay(2,7)
                    bit = available & -available
                    v = bit.bit_length()-1
                    ordered.append(v)
                    bounds.append(c)
                    remaining ^= bit
                    available &= ~bit & ~rows[v]
            return ordered,bounds
        finally:
            color_work += meter.used - start

    def expand(r,rsize,p):
        nonlocal nodes,color_calls,size_calls,route_work
        meter.pay(1,1)
        nodes += 1
        needed = best_size-rsize+1
        if p.bit_count() < needed:
            return
        p,n,degree_sum,maximum_degree = core(p,needed)
        if not p:
            return
        # Both static controls route with a trivial choice; adaptive policies
        # pay nonzero feature-rule evaluation in addition to shared stats.
        start = meter.used
        try:
            meter.pay(1 if policy in ("always_color","never_color") else 6)
            use_color = choose_color(policy,n,degree_sum,maximum_degree,needed)
        finally:
            route_work += meter.used-start
        if use_color:
            color_calls += 1
            ordered,bounds = color(p)
        else:
            size_calls += 1
            ordered,bounds = [],[]
            for v in _vertices(p):
                meter.pay(2,3)
                ordered.append(v)
                bounds.append(len(ordered))
        # Base order is canonical ID position; coloring changes order through
        # the bound classes as required for sound prefix upper bounds.
        for v,bound in zip(reversed(ordered),reversed(bounds)):
            meter.pay(1,2)
            if rsize + bound <= best_size:
                return
            bit = 1 << v
            if not p & bit:
                continue
            new = r | bit
            nr = rsize+1
            improve(new,nr)
            meter.pay(1,2)
            child = p & rows[v]
            if child:
                expand(new,nr,child)
            p ^= bit

    status = "complete"
    if graph.size > 1:
        try:
            p,r,rsize = graph.all_vertices,0,0
            while p:
                meter.pay(1,5)
                bit = p & -p
                v = bit.bit_length()-1
                r |= bit
                p &= rows[v]
                rsize += 1
                improve(r,rsize)
            # If greedy witness includes every vertex, its cardinality is
            # already an independently checkable upper bound; no search.
            if best_size < graph.size:
                expand(0,0,graph.all_vertices)
        except _Cutoff:
            status = "budget_exhausted"
    # Structural receipt label is separate from route; original verifier can
    # check normalized clique feasibility, but not the completeness claim.
    search = SearchResult("max_clique_hybrid", tuple(graph.ids[v] for v in _vertices(best)),
                          status,meter.used,meter.budget,
                          best_size if status == "complete" else graph.size)
    return HybridResult(search,policy,nodes,core_pruned,core_empty,
                        color_calls,size_calls,route_work,color_work,core_work)


def verify_hybrid_result(graph: CompatibilityGraph, result: HybridResult,
                         *, budget: int, policy: str) -> bool:
    """Verify local clique witness and receipt schema, not global completeness."""
    if (not isinstance(result,HybridResult) or policy not in POLICIES
            or result.policy != policy or not isinstance(result.search,SearchResult)
            or result.search.operator != "max_clique_hybrid"):
        return False
    counters = (result.nodes,result.core_pruned_vertices,result.core_empty_nodes,
                result.color_calls,result.size_calls,result.route_work,
                result.color_work,result.core_work)
    if any(type(x) is not int or x < 0 for x in counters):
        return False
    if (result.color_calls+result.size_calls > result.nodes
            or result.core_empty_nodes > result.nodes
            or result.route_work+result.color_work+result.core_work > result.search.work):
        return False
    if policy == "always_color" and result.size_calls:
        return False
    if policy == "never_color" and result.color_calls:
        return False
    # Reuse only independently implemented local witness/schema validation.
    return verify_search_result(graph,replace(result.search,operator="max_clique_color"),
                                operator="max_clique_color",budget=budget)
