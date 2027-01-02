"""Bounded degree-core and missing-neighbor reductions for relaxed hypotheses.

Independent reference implementation inspired by Gao (k-plex, 2018) and
FastQC's nonhereditary selected-set degree bounds. All positive edges are
explicit compatibility; known forbidden pairs never occur in any output.
No relaxed result is an epistemic proof. Both new modes share one feasible
greedy seed; only "pruned" uses target-degree and missing allowance pruning.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from operator import index

try:
    from .operators import CompatibilityGraph, SearchResult, verify_search_result, MAX_VERTICES
    from .hybrid_clique import _Work, _Cutoff, _vertices
except ImportError:
    from operators import CompatibilityGraph, SearchResult, verify_search_result, MAX_VERTICES
    from hybrid_clique import _Work, _Cutoff, _vertices


@dataclass(frozen=True)
class RelaxedCoreResult:
    search: SearchResult
    mode: str
    parameter: tuple[int,...]
    seed_work: int
    seed_size: int
    reduction_work: int
    degree_removed: int
    allowance_removed: int
    rejected_branches: int
    nodes: int


def _integer(value,name,lo,hi):
    if isinstance(value,bool):raise ValueError(name)
    try:v=index(value)
    except TypeError as exc:raise ValueError(name) from exc
    if not lo<=v<=hi:raise ValueError(name)
    return v


def relaxed_core_max(graph: CompatibilityGraph,budget: int,*,
                     k: int|None=None,numerator: int|None=None,
                     denominator: int|None=None,mode: str="pruned")->RelaxedCoreResult:
    """Return max k-plex or exact-degree QC, with explicit budget cutoff."""
    if mode not in ("seeded","pruned"):raise ValueError("unknown mode")
    if k is not None:
        k=_integer(k,"k",1,MAX_VERTICES)
        if numerator is not None or denominator is not None:
            raise ValueError("choose exactly one relaxed criterion")
        param=(k,)
    else:
        denominator=_integer(denominator,"denominator",1,1_000_000)
        numerator=_integer(numerator,"numerator",1,denominator)
        param=(numerator,denominator)
    meter=_Work(budget,graph.size)
    rows=graph.rows;forbidden=graph.forbidden
    best=1 if graph.size else 0
    bestsize=best.bit_count()
    seed_work=0;seed_size=bestsize;reduction_work=0
    degree_removed=allowance_removed=rejected_branches=nodes=0

    def minimum(size):
        if k is not None:return max(0,size-k)
        return max(0,(numerator*(size-1)+denominator-1)//denominator)

    def allowance(size):
        if k is not None:return k-1
        return max(0,size-1-minimum(size))

    def qualifies(mask,size):
        threshold=minimum(size)
        for v in _vertices(mask):
            meter.pay(1,4)
            if (rows[v]&mask).bit_count()<threshold:return False
        return True

    def improve(r,s):
        nonlocal best,bestsize
        if s>bestsize:best,bestsize=r,s

    def seed():
        nonlocal seed_work,seed_size
        r=0;s=0
        start=meter.used
        try:
            for v in _vertices(graph.all_vertices):
                meter.pay(1,5)
                if forbidden[v]&r:continue
                new=r|(1<<v)
                if qualifies(new,s+1):
                    r=new;s+=1;improve(r,s)
        finally:
            seed_work=meter.used-start
            seed_size=bestsize

    def basic_feasible(r,p,s):
        # Original reference style: selected vertices must have enough
        # possible neighbors for the current selected cardinality.
        if not s:return True
        threshold=minimum(s)
        for v in _vertices(r):
            meter.pay(1,5)
            if (rows[v]&(r|p)).bit_count()<threshold:return False
        return True

    def reduce(r,p,s):
        """Necessary conditions for ANY improving extension; exact integers."""
        nonlocal reduction_work,degree_removed,allowance_removed,rejected_branches
        start=meter.used
        try:
            while p:
                meter.pay(2,3)
                U=r|p
                cap=s+p.bit_count()
                target=bestsize+1
                if cap<target or cap<s:
                    rejected_branches+=1;return 0
                threshold=minimum(target)
                selected=[]
                for v in _vertices(r):
                    meter.pay(2,7)
                    dU=(rows[v]&U).bit_count()
                    if dU<threshold:
                        rejected_branches+=1;return 0
                    miss=s-1-(rows[v]&r).bit_count()
                    # Any selected vertex's max possible degree bounds
                    # the largest final size even if the prefix is invalid.
                    localcap=(dU+k if k is not None else (dU*denominator)//numerator+1)
                    cap=min(cap,localcap)
                    selected.append((v,miss))
                if cap<target or cap<s:
                    rejected_branches+=1;return 0
                allowed=allowance(cap)
                degree_reject=0
                missing_reject=0
                # A selected vertex exhausted all potential nonneighbors
                # even at largest possible final size: every future member
                # must be adjacent to it. This is safe for QC without
                # assuming a currently invalid prefix is unrepairable.
                for v,miss in selected:
                    meter.pay(2,2)
                    if miss>allowed:
                        rejected_branches+=1;return 0
                    if miss==allowed:
                        meter.pay(0,2)
                        missing_reject|=p&~rows[v]
                for v in _vertices(p):
                    meter.pay(2,5)
                    dU=(rows[v]&U).bit_count()
                    bit=1<<v
                    if dU<threshold:
                        meter.pay(0,1);degree_reject|=bit
                        continue
                    meter.pay(1,5)
                    if forbidden[v]&r or s-(rows[v]&r).bit_count()>allowed:
                        meter.pay(0,1);missing_reject|=bit
                meter.pay(2,5)
                reject=degree_reject|missing_reject
                if not reject:return p
                degree_removed+=degree_reject.bit_count()
                allowance_removed+=(missing_reject&~degree_reject).bit_count()
                p&=~reject
            rejected_branches+=1
            return 0
        finally:
            reduction_work+=meter.used-start

    def expand(r,p,s,known_valid):
        nonlocal nodes
        meter.pay(1,1)
        nodes+=1
        if s+p.bit_count()<=bestsize:return
        if s>bestsize and (known_valid or qualifies(r,s)):
            improve(r,s)
        if mode=="pruned":
            p=reduce(r,p,s)
            if not p:return
        elif not basic_feasible(r,p,s):return
        while p:
            meter.pay(1,5)
            if s+p.bit_count()<=bestsize:return
            bit=p&-p;v=bit.bit_length()-1
            p^=bit;new=r|bit;ns=s+1
            child=p&~forbidden[v]
            if k is None:
                # Not hereditary: never discard because current prefix fails.
                expand(new,child,ns,False)
            elif mode=="pruned":
                # reduce verified v's missing count and every saturated
                # selected constraint. Each included v preserves heredity.
                expand(new,child,ns,True)
            elif qualifies(new,ns):
                expand(new,child,ns,True)

    status="complete"
    if graph.size>1:
        try:
            seed()
            if bestsize<graph.size:
                expand(0,graph.all_vertices,0,True)
        except _Cutoff:
            status="budget_exhausted"
    if bestsize==graph.size:status="complete"
    # Separate bounded witness materialization/verification, same as prior.
    ids=tuple(_vertices(best))
    gaps=[]
    for i,v in enumerate(ids):
        if forbidden[v]&best:raise AssertionError("hard conflict in witness")
        if (rows[v]&best).bit_count()<minimum(bestsize):raise AssertionError("invalid hypothesis")
        for u in ids[i+1:]:
            if not rows[v]&(1<<u):gaps.append((graph.ids[v],graph.ids[u]))
    search=SearchResult("max_kplex_core" if k is not None else "max_quasiclique_core",
                       tuple(graph.ids[v] for v in ids),status,meter.used,meter.budget,
                       bestsize if status=="complete" else graph.size,
                       tuple(gaps),"hypothesis")
    return RelaxedCoreResult(search,mode,param,seed_work,seed_size,reduction_work,
                             degree_removed,allowance_removed,rejected_branches,nodes)


def verify_relaxed_core(graph: CompatibilityGraph,result: RelaxedCoreResult,*,
                        budget: int,k:int|None=None,numerator:int|None=None,
                        denominator:int|None=None,mode:str="pruned")->bool:
    """Independent local witness/receipt check; not independent optimum proof."""
    if (not isinstance(result,RelaxedCoreResult) or not isinstance(result.search,SearchResult)
            or mode not in ("seeded","pruned") or result.mode!=mode):
        return False
    counters=(result.seed_work,result.seed_size,result.reduction_work,
              result.degree_removed,result.allowance_removed,result.rejected_branches,result.nodes)
    if any(type(x) is not int or x<0 for x in counters):return False
    if (type(result.search.work) is not int or
            result.seed_work+result.reduction_work>result.search.work
            or result.seed_size>len(result.search.witness)
            or result.rejected_branches>result.nodes):
        return False
    if mode=="seeded" and any((result.reduction_work,result.degree_removed,
                               result.allowance_removed,result.rejected_branches)):
        return False
    if k is not None:
        if result.parameter!=(k,) or result.search.operator!="max_kplex_core":return False
        return verify_search_result(graph,replace(result.search,operator="max_kplex"),
                                    operator="max_kplex",budget=budget,k=k)
    if (result.parameter!=(numerator,denominator)
            or result.search.operator!="max_quasiclique_core"):
        return False
    return verify_search_result(graph,replace(result.search,operator="max_quasiclique"),
                    operator="max_quasiclique",budget=budget,numerator=numerator,denominator=denominator)
