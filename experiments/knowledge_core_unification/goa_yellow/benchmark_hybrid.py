"""Locked FIT/CAL/HELD evaluation from HYBRID_PROTOCOL.md."""
from __future__ import annotations

from itertools import combinations
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

try:
    from .operators import CompatibilityGraph, max_clique, verify_search_result
    from .hybrid_clique import hybrid_max_clique, verify_hybrid_result
except ImportError:
    from operators import CompatibilityGraph, max_clique, verify_search_result
    from hybrid_clique import hybrid_max_clique, verify_hybrid_result

HERE = Path(__file__).parent
LOCK_HASH = "ae09c2ce2469c5c175a1e54a1b1ca909de832fec28d64a294a472487ed0639a4"
SPLITS = {"FIT":(701,703,707),"CAL":(801,803,807),"HELD":(901,903,907,911,913)}
FAMILIES = ("p08","p30","p65","p90","disjoint","multipartite",
            "near_multipartite","planted","overlap_chain","communities")
SIZES = (24,48,96,192)
BUDGETS = (8000,40000)
STATIC = ("original_color","original_size","always_color","never_color")
ADAPTIVE = tuple("ABCDEF")


def generate(family,n,seed):
    # Independent RNGs ensure graph compatibility does not depend on the
    # conflict classification or permutations. Seeds unique by split/cell.
    salt = seed*1_000_000 + n*100 + FAMILIES.index(family)
    rng = random.Random(salt)
    forbidden_rng = random.Random(salt + 70_000_000_000)
    permutation_rng = random.Random(salt + 80_000_000_000)
    ids = tuple(f"v{i}" for i in range(n))
    lookup = [*ids]
    permutation_rng.shuffle(lookup)

    def connected(i,j):
        if family.startswith("p") and family[1:].isdigit():
            return rng.random() < int(family[1:])/100
        if family == "disjoint":
            return i*6//n == j*6//n
        if family == "multipartite":
            return i//3 != j//3
        if family == "near_multipartite":
            return rng.random() < (.03 if i//3 == j//3 else .88)
        if family == "planted":
            return j < n//5 or rng.random() < .12
        if family == "overlap_chain":
            # Pair within at least one size-6 block with stride 4.
            return any(start <= i and j < start+6
                       for start in range(max(0,(i-5)//4*4),i+1,4))
        if family == "communities":
            p = .55 if j<n//2 else (.10 if i>=n//2 else .04)
            return rng.random() < p
        raise AssertionError(family)

    exact = {"multipartite":(n+2)//3,"disjoint":n//6,"overlap_chain":6}.get(family)
    e,f=[],[]
    t = time.perf_counter_ns()
    for i,j in combinations(range(n),2):
        pair = lookup[i],lookup[j]
        if connected(i,j):
            e.append(pair)
        elif forbidden_rng.random() < .20:
            f.append(pair)
    # Shuffle HKB-like local handles as well as which id maps to a latent
    # planted coordinate; color/prefix order is therefore not a hidden oracle.
    order = list(ids)
    permutation_rng.shuffle(order)
    gen_ms = (time.perf_counter_ns()-t)/1e6
    t = time.perf_counter_ns()
    graph = CompatibilityGraph.from_edges(order,e,f)
    construct_ms=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns()
    CompatibilityGraph(graph.ids,graph.rows,graph.forbidden)
    validate_ms=(time.perf_counter_ns()-t)/1e6
    return graph,exact,len(e),len(f),gen_ms,construct_ms,validate_ms


def timed_run(graph,budget,policy):
    if policy.startswith("original_"):
        coloring = policy == "original_color"
        call = lambda: max_clique(graph,budget,coloring=coloring)
        verify = lambda r: verify_search_result(graph,r,
                    operator=("max_clique_color" if coloring else "max_clique_uncolored"),budget=budget)
        t = time.perf_counter_ns()
        original = call()
        ms=(time.perf_counter_ns()-t)/1e6
        assert original == call()
        t=time.perf_counter_ns()
        assert verify(original)
        verify_ms=(time.perf_counter_ns()-t)/1e6
        r=original
        counters=[None]*8
    else:
        call = lambda: hybrid_max_clique(graph,budget,policy=policy)
        t = time.perf_counter_ns()
        result = call()
        ms=(time.perf_counter_ns()-t)/1e6
        assert result == call()
        t=time.perf_counter_ns()
        assert verify_hybrid_result(graph,result,budget=budget,policy=policy)
        verify_ms=(time.perf_counter_ns()-t)/1e6
        r=result.search
        counters=[result.nodes,result.core_pruned_vertices,result.core_empty_nodes,
                  result.color_calls,result.size_calls,result.route_work,
                  result.color_work,result.core_work]
    assert r.work <= budget
    return [int(r.complete),len(r.witness),r.upper_bound,r.work,
            round(ms,5),round(verify_ms,5)] + counters


def score(rows,policy):
    rr=[row for row in rows if row[2]==policy]
    return {"attempts":len(rr),"complete":sum(r[3] for r in rr),
            "witness_sum":sum(r[4] for r in rr),"work_sum":sum(r[6] for r in rr),
            "median_ms":round(statistics.median(r[7] for r in rr),5),
            "size_min":min(r[4] for r in rr)}


def select(scores,choices):
    return min(choices,key=lambda p:(-scores[p]["complete"],-scores[p]["witness_sum"],
                                     scores[p]["work_sum"],p))


def run():
    assert hashlib.sha256((HERE/"HYBRID_PROTOCOL.md").read_bytes()).hexdigest()==LOCK_HASH
    cells=[]
    rows=[]
    split_rows={}
    all_scores={}
    chosen_adaptive=chosen_static=None
    for split,seeds in SPLITS.items():
        split_out=[]
        if split=="HELD":
            assert chosen_adaptive is not None and chosen_static is not None
            policies=STATIC+(chosen_adaptive,)
        else:
            policies=STATIC+ADAPTIVE
        for seed in seeds:
            for n in SIZES:
                for family in FAMILIES:
                    graph,exact,m,f,gms,cms,vms=generate(family,n,seed)
                    cell=len(cells)
                    cells.append([split,seed,n,family,exact,m,f,round(gms,5),
                                   round(cms,5),round(vms,5)])
                    for budget in BUDGETS:
                        for policy in policies:
                            values=timed_run(graph,budget,policy)
                            if exact is not None:
                                assert values[1] <= exact <= values[2], (family,seed,n,policy,values,exact)
                                if values[0]:
                                    assert values[1] == exact
                            row=[cell,budget,policy]+values
                            split_out.append(row)
                            rows.append(row)
        split_rows[split]=split_out
        all_scores[split]={policy:score(split_out,policy) for policy in policies}
        if split=="CAL":
            chosen_adaptive=select(all_scores[split],ADAPTIVE)
            chosen_static=select(all_scores[split],STATIC)
            # Freeze selection immediately before constructing/evaluating any
            # held graph. Output file independently records the lock.
            selection={"protocol_sha256":LOCK_HASH,"FIT":all_scores["FIT"],
                       "CAL":all_scores["CAL"],"chosen_adaptive":chosen_adaptive,
                       "chosen_static":chosen_static,"held_graphs_seen":0}
            (HERE/"HYBRID_SELECTION_LOCK.json").write_text(json.dumps(selection,indent=2)+"\n")
            print("FROZEN",chosen_adaptive,chosen_static,flush=True)
    hh=split_rows["HELD"]
    by={(r[0],r[1],r[2]):r for r in hh}
    paired={}
    for baseline in STATIC:
        for family in ("ALL",)+FAMILIES:
            aa=[r for r in hh if r[2]==chosen_adaptive and
                    (family=="ALL" or cells[r[0]][3]==family)]
            bs=[by[r[0],r[1],baseline] for r in aa]
            # Certification takes precedence, then feasible size. Work is
            # tracked separately, not silently used as a win criterion.
            wins=sum((a[3],a[4])>(b[3],b[4]) for a,b in zip(aa,bs))
            losses=sum((a[3],a[4])<(b[3],b[4]) for a,b in zip(aa,bs))
            paired[f"{baseline}:{family}"]={
                "attempts":len(aa),"win":wins,"tie":len(aa)-wins-losses,"loss":losses,
                "adaptive_complete":sum(a[3] for a in aa),"baseline_complete":sum(b[3] for b in bs),
                "adaptive_witness_sum":sum(a[4] for a in aa),"baseline_witness_sum":sum(b[4] for b in bs),
                "adaptive_work":sum(a[6] for a in aa),"baseline_work":sum(b[6] for b in bs),
            }
    dynamic=sum(r[2]==chosen_adaptive and r[12] is not None and r[12]>0 and r[13]>0 for r in hh)
    # row: cell budget policy complete size upper work ms verify_ms nodes core_pruned
    # core_empty color_calls size_calls route_work color_work core_work
    known=[r for r in rows if cells[r[0]][4] is not None]
    evidence={
        "scope":"synthetic finite compatibility graph, whole charged search work, not physical ATP",
        "protocol_sha256":LOCK_HASH,"chosen_adaptive":chosen_adaptive,"chosen_static":chosen_static,
        "scores":all_scores,"held_pairings":paired,"held_adaptive_mixed_route_cases":dynamic,
        "known_truth_rows":len(known),"known_truth_complete_rows":sum(r[3] for r in known),
        "cell_columns":["split","seed","n","family","known_exact_max","edge_count","forbidden_count",
                        "generation_ms","construction_incl_validation_ms","repeat_validation_ms"],
        "cells":cells,
        "row_columns":["cell","budget","policy","complete","size","upper_bound","work","ms","verify_ms",
                       "nodes","core_pruned","core_empty","color_calls","size_calls","route_work","color_work","core_work"],
        "rows":rows,
    }
    (HERE/"HYBRID_BENCHMARK.json").write_text(json.dumps(evidence,separators=(",",":"))+"\n")
    print("HELD",all_scores["HELD"],flush=True)
    print("PAIRED",paired[f"{chosen_static}:ALL"],flush=True)


if __name__=="__main__":
    run()
