"""Fresh preregistered equal-budget component solver comparison."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import statistics
import time

try:
    from .operators import CompatibilityGraph,maximal_cliques,verify_enumeration_result
    from .hybrid_clique import hybrid_max_clique,verify_hybrid_result
    from .component_clique import (component_max_clique,component_maximal_cliques,
       verify_component_result,verify_component_enumeration)
except ImportError:
    from operators import CompatibilityGraph,maximal_cliques,verify_enumeration_result
    from hybrid_clique import hybrid_max_clique,verify_hybrid_result
    from component_clique import (component_max_clique,component_maximal_cliques,
       verify_component_result,verify_component_enumeration)

HERE=Path(__file__).parent
LOCK_HASH="a2029cc3189d61cdcfb8345c7bcb5ba45c9599e7041e5e54490e5195dab273dd"
FAMILIES=("disjoint_dense","disjoint_cliques","heterogeneous_disjoint",
          "connected_sparse","connected_dense","multipartite",
          "functional","functional_disconnected","functional_connected")
SEEDS=(2101,2103,2107,2111,2113)
SIZES=(24,48,96,192)
BUDGETS=(8000,40000)
MAXMETHODS=("static_color","component_no_groups","component_with_groups")
ENUMMETHODS=("pivot_bk","component_bk")


def build(family,n,seed):
    salt=seed*1_000_000+n*100+FAMILIES.index(family)
    rng=random.Random(salt); frng=random.Random(salt+90_000_000_000)
    prng=random.Random(salt+91_000_000_000)
    ids=[f"v{i}" for i in range(n)]
    latent=ids.copy();prng.shuffle(latent)
    width=n//6
    slot=lambda i:i//width
    bucket=lambda i:(i%width)*3//width
    hetero=lambda i:0 if i<n//2 else 1+(i-n//2)*4//(n//2)
    func=family.startswith("functional")
    t=time.perf_counter_ns()
    e=[];f=[]
    for i,j in combinations(range(n),2):
        pair=latent[i],latent[j]
        if func and slot(i)==slot(j) and bucket(i)!=bucket(j):
            f.append(pair);continue
        if func and slot(i)==slot(j):
            connected=True
        elif family=="disjoint_dense":
            connected=slot(i)==slot(j) and rng.random()<.70
        elif family=="disjoint_cliques":
            connected=slot(i)==slot(j)
        elif family=="heterogeneous_disjoint":
            connected=hetero(i)==hetero(j) and rng.random()<(.72 if hetero(i)==0 else .13)
        elif family=="connected_sparse":
            connected=j==i+1 or rng.random()<.06
        elif family=="connected_dense":
            connected=j==i+1 or rng.random()<.70
        elif family=="multipartite":
            connected=i//3!=j//3
        elif family=="functional":
            connected=rng.random()<.35
        elif family=="functional_disconnected":
            connected=False
        elif family=="functional_connected":
            connected=(j==i+1 and slot(i)!=slot(j)) or rng.random()<.30
        else: raise AssertionError
        if connected:e.append(pair)
        elif frng.random()<.15:f.append(pair)
    groups=()
    if func:
        groups=tuple(tuple(tuple(latent[i] for i in range(n) if slot(i)==s and bucket(i)==b)
                            for b in range(3)) for s in range(6))
    prng.shuffle(ids)
    generation=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns()
    g=CompatibilityGraph.from_edges(ids,e,f)
    construction=(time.perf_counter_ns()-t)/1e6
    truth={"disjoint_cliques":width,"multipartite":n//3,
           "functional_disconnected":max(sum(bucket(i)==b for i in range(width)) for b in range(3))}.get(family)
    return g,groups,truth,len(e),len(f),generation,construction


def run():
    assert hashlib.sha256((HERE/"COMPONENT_PROTOCOL.md").read_bytes()).hexdigest()==LOCK_HASH
    cells=[];maxrows=[];enumrows=[]
    for seed in SEEDS:
        for n in SIZES:
            for family in FAMILIES:
                g,groups,truth,ne,nf,gen,construction=build(family,n,seed)
                cell=len(cells)
                cells.append([seed,n,family,truth,ne,nf,round(gen,5),round(construction,5)])
                for b in BUDGETS:
                    for m in MAXMETHODS:
                        if m=="static_color":
                            call=lambda:hybrid_max_clique(g,b,policy="always_color")
                            verify=lambda r:verify_hybrid_result(g,r,budget=b,policy="always_color")
                        else:
                            gs=groups if m=="component_with_groups" else ()
                            call=lambda:component_max_clique(g,b,groups=gs)
                            verify=lambda r:verify_component_result(g,r,budget=b,groups=gs)
                        t=time.perf_counter_ns();r=call();ms=(time.perf_counter_ns()-t)/1e6
                        assert r==call()
                        t=time.perf_counter_ns();assert verify(r),(family,n,seed,b,m,r)
                        vms=(time.perf_counter_ns()-t)/1e6
                        s=r.search
                        independent=(int(r.independently_certified) if m!="static_color"
                                     else int(len(s.witness)==g.size))
                        upper=(r.independent_upper if m!="static_color" else g.size)
                        pre=(r.preprocessing_work if m!="static_color" else None)
                        if truth is not None:
                            assert len(s.witness)<=truth<=s.upper_bound<=upper
                            if s.complete or independent:assert len(s.witness)==truth
                        maxrows.append([cell,b,m,int(s.complete),len(s.witness),s.upper_bound,s.work,
                                        independent,upper,pre,round(ms,5),round(vms,5)])
                    for m in ENUMMETHODS:
                        if m=="pivot_bk":
                            call=lambda:maximal_cliques(g,b,degeneracy=False,output_limit=128)
                            verify=lambda e:verify_enumeration_result(g,e,budget=b,output_limit=128,
                                                     degeneracy=False,pivoting=True)
                        else:
                            call=lambda:component_maximal_cliques(g,b,output_limit=128)
                            verify=lambda e:verify_component_enumeration(g,e,budget=b,output_limit=128)
                        t=time.perf_counter_ns();r=call();ms=(time.perf_counter_ns()-t)/1e6
                        assert r==call()
                        t=time.perf_counter_ns();assert verify(r)
                        vms=(time.perf_counter_ns()-t)/1e6
                        e=r if m=="pivot_bk" else r.result
                        enumrows.append([cell,b,m,e.status,len(e.witnesses),e.work,round(ms,5),round(vms,5)])
    def maxsummary(rows):
        return {"attempts":len(rows),"complete":sum(r[3] for r in rows),
                "witness_sum":sum(r[4] for r in rows),"work_sum":sum(r[6] for r in rows),
                "independently_certified":sum(r[7] for r in rows),
                "median_ms":round(statistics.median(r[10] for r in rows),5)}
    by={(r[0],r[1],r[2]):r for r in maxrows}
    maxsummaries={};enumsummaries={};paired={}
    for family in ("ALL",)+FAMILIES:
        for method in MAXMETHODS:
            rr=[r for r in maxrows if r[2]==method and (family=="ALL" or cells[r[0]][2]==family)]
            maxsummaries[f"{method}:{family}"]=maxsummary(rr)
            if method!="static_color":
                base=[by[r[0],r[1],"static_color"] for r in rr]
                wins=sum((r[3],r[4])>(b[3],b[4]) for r,b in zip(rr,base))
                losses=sum((r[3],r[4])<(b[3],b[4]) for r,b in zip(rr,base))
                paired[f"{method}:{family}"]={"win":wins,"tie":len(rr)-wins-losses,"loss":losses}
        for method in ENUMMETHODS:
            rr=[r for r in enumrows if r[2]==method and (family=="ALL" or cells[r[0]][2]==family)]
            enumsummaries[f"{method}:{family}"]={"attempts":len(rr),
                "complete":sum(r[3]=="complete" for r in rr),
                "budget_exhausted":sum(r[3]=="budget_exhausted" for r in rr),
                "output_limit":sum(r[3]=="output_limit" for r in rr),
                "witness_count":sum(r[4] for r in rr),"work_sum":sum(r[5] for r in rr),
                "median_ms":round(statistics.median(r[6] for r in rr),5)}
    data={"scope":"detached synthetic finite compatibility graph, charged search units not ATP",
          "protocol_sha256":LOCK_HASH,"max_summary":maxsummaries,"enum_summary":enumsummaries,
          "paired":paired,"cell_columns":["seed","n","family","known_max","edges","forbidden",
              "generation_ms","construction_incl_validation_ms"],"cells":cells,
          "max_columns":["cell","budget","method","complete","size","upper_bound","work",
                         "independent_optimum","independent_upper","preprocessing_work","ms","verify_ms"],
          "max_rows":maxrows,"enum_columns":["cell","budget","method","status","witness_count","work","ms","verify_ms"],
          "enum_rows":enumrows}
    (HERE/"COMPONENT_BENCHMARK.json").write_text(json.dumps(data,separators=(",",":"))+"\n")
    for m in MAXMETHODS:print(m,maxsummaries[f"{m}:ALL"])
    for m in ENUMMETHODS:print(m,enumsummaries[f"{m}:ALL"])
    print("paired",paired["component_with_groups:ALL"])


if __name__=="__main__":
    run()
