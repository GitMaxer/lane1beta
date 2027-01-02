"""Reproducible detached synthetic benchmark; no HKB/native claim."""
from __future__ import annotations
from itertools import combinations
import json
import random
import statistics
import time
from pathlib import Path

try:
    from .operators import (CompatibilityGraph, max_clique, maximal_cliques,
                            max_kplex, max_quasiclique, verify_search_result,
                            verify_enumeration_result)
except ImportError:
    from operators import (CompatibilityGraph, max_clique, maximal_cliques,
                           max_kplex, max_quasiclique, verify_search_result,
                            verify_enumeration_result)


def build(family, n, seed):
    rng = random.Random(seed)
    ids = tuple(f"f{i}" for i in range(n))
    if family == "planted":
        # Disjoint cliques, exact maximum and number of maximal cliques known.
        groups = [i//(max(3,n//8)) for i in range(n)]
        edge = lambda i,j: groups[i] == groups[j]
        sizes = [groups.count(g) for g in set(groups)]
        truth = max(sizes)
        maximal_count = len(sizes)
    elif family == "multipartite":
        # Complete 3-element independent parts (Moon-Moser family).
        edge = lambda i,j: i//3 != j//3
        truth = (n+2)//3
        maximal_count = 3**(n//3) * max(1,n%3)
    else:
        prob = .06 if family == "sparse" else .70
        edge = lambda i,j: rng.random() < prob
        truth = maximal_count = None
    t0 = time.perf_counter_ns()
    compatible, forbidden = [], []
    for i,j in combinations(range(n),2):
        if edge(i,j):
            compatible.append((ids[i],ids[j]))
        elif rng.random() < .15:
            forbidden.append((ids[i],ids[j]))
    generation_ms = (time.perf_counter_ns()-t0)/1e6
    t0 = time.perf_counter_ns()
    graph = CompatibilityGraph.from_edges(ids, compatible, forbidden)
    construction_ms = (time.perf_counter_ns()-t0)/1e6
    t0 = time.perf_counter_ns()
    # Validation-only repeat: no edge ingestion or tuple materialization.
    CompatibilityGraph(graph.ids, graph.rows, graph.forbidden)
    validation_ms = (time.perf_counter_ns()-t0)/1e6
    return graph, truth, maximal_count, len(compatible), len(forbidden), generation_ms, construction_ms, validation_ms


def run():
    rows = []
    cells = [(family,n,seed) for family in ("sparse","dense","planted")
             for n in (32,64,128,256,512) for seed in (9101,9103,9107)]
    cells += [("multipartite",n,9109) for n in (12,24,48,96)]
    for family,n,seed in cells:
        graph, truth, maximal_count, edges, forbids, generation_ms, construction_ms, validation_ms = build(family,n,seed)
        for budget in (20000,100000):
            methods = {
                "max_color": lambda: max_clique(graph,budget),
                "max_uncolored": lambda: max_clique(graph,budget,coloring=False),
                "bk_pivot": lambda: maximal_cliques(graph,budget,degeneracy=False,output_limit=512),
                "bk_deg_pivot": lambda: maximal_cliques(graph,budget,degeneracy=True,output_limit=512),
                "bk_deg_no_pivot": lambda: maximal_cliques(graph,budget,degeneracy=True,pivoting=False,output_limit=512),
                "kplex2": lambda: max_kplex(graph,budget,k=2),
                "qc2of3": lambda: max_quasiclique(graph,budget,numerator=2,denominator=3),
            }
            cell = dict(family=family,n=n,seed=seed,edges=edges,forbidden=forbids,budget=budget,
                        exact_max=truth,exact_maximal_count=maximal_count,
                        edge_generation_ms=round(generation_ms,4),
                        graph_construction_including_validation_ms=round(construction_ms,4),
                        repeat_validation_only_ms=round(validation_ms,4))
            for method, call in methods.items():
                samples = []
                for _ in range(3):
                    t0 = time.perf_counter_ns()
                    r = call()
                    samples.append((time.perf_counter_ns()-t0)/1e6)
                row = dict(cell,method=method,status=r.status,work=r.work,
                           median_ms=round(statistics.median(samples),4))
                t0 = time.perf_counter_ns()
                if hasattr(r,"witness"):
                    verified = verify_search_result(graph,r,operator=r.operator,budget=budget)
                    row["verify_ms"] = round((time.perf_counter_ns()-t0)/1e6,4)
                    assert verified
                    row.update(size=len(r.witness),upper_bound=r.upper_bound,
                               missing_pair_count=len(r.missing_pairs),epistemic_kind=r.epistemic_kind)
                    if method.startswith("max_") and truth is not None:
                        assert len(r.witness) <= truth <= r.upper_bound
                        if r.complete:
                            assert len(r.witness) == truth
                else:
                    verified = verify_enumeration_result(graph,r,budget=budget,output_limit=512,
                          degeneracy=(method != "bk_pivot"),pivoting=(method != "bk_deg_no_pivot"))
                    row["verify_ms"] = round((time.perf_counter_ns()-t0)/1e6,4)
                    assert verified
                    row.update(count=len(r.witnesses),largest=max(map(len,r.witnesses),default=0))
                    if maximal_count is not None:
                        assert len(r.witnesses) <= maximal_count
                        if r.complete:
                            assert len(r.witnesses) == maximal_count
                rows.append(row)
    summary = {}
    for family in ("sparse","dense","planted","multipartite"):
        for budget in (20000,100000):
            for method in sorted({r["method"] for r in rows}):
                rr = [r for r in rows if r["family"] == family and r["method"] == method and r["budget"] == budget]
                summary[f"{family}:{budget}:{method}"] = {
                    "complete":sum(r["status"]=="complete" for r in rr),"attempts":len(rr),
                    "median_work":statistics.median(r["work"] for r in rr),
                    "median_ms":round(statistics.median(r["median_ms"] for r in rr),4),
                    "median_size_or_count":statistics.median(r.get("size",r.get("count")) for r in rr),
                }
    return {"scope":"synthetic compatibility graphs; search work cap, not wall time or chemistry; "
                     "three timing repeats in one CPU process while other tasks may run; setup separate; "
                     "no semantic proof or native execution", "rows":rows,"summary":summary}


if __name__ == "__main__":
    out = Path(__file__).with_name("OPERATORS_BENCHMARK.json")
    out.write_text(json.dumps(run(),indent=2)+"\n")
    print(out)
