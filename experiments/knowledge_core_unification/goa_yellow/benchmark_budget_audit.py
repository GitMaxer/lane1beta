"""Fresh preregistered audit-cost panel; no search quality retuning."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import statistics
import time

try:
    from .operators import (CompatibilityGraph,max_clique,max_kplex,max_quasiclique,maximal_cliques,
                            verify_search_result,verify_enumeration_result)
    from .hybrid_clique import hybrid_max_clique,verify_hybrid_result
    from .relaxed_core import relaxed_core_max,verify_relaxed_core
    from .root_certificate import root_certificate_max_clique,verify_root_certificate
    from .component_clique import component_maximal_cliques,verify_component_enumeration
    from .budget_audit import (audit_search_result,audit_hybrid_result,audit_relaxed_core,
        audit_root_certificate,audit_enumeration_result,audit_component_enumeration,worst_case_audit_reserve)
except ImportError:
    from operators import (CompatibilityGraph,max_clique,max_kplex,max_quasiclique,maximal_cliques,
                            verify_search_result,verify_enumeration_result)
    from hybrid_clique import hybrid_max_clique,verify_hybrid_result
    from relaxed_core import relaxed_core_max,verify_relaxed_core
    from root_certificate import root_certificate_max_clique,verify_root_certificate
    from component_clique import component_maximal_cliques,verify_component_enumeration
    from budget_audit import (audit_search_result,audit_hybrid_result,audit_relaxed_core,
        audit_root_certificate,audit_enumeration_result,audit_component_enumeration,worst_case_audit_reserve)

HERE=Path(__file__).parent
LOCK_HASH="ed5a2e274ea17652b67286be587abc0cea976aa105d6414c78e774d7b09a825d"
SEEDS=(5101,5103,5107)
SIZES=(6,16,32,64,128)
BUDGETS=(4000,20000)
FAMILIES=("sparse","dense","disjoint","multipartite","functional")
METHODS=("clique","hybrid","root_certificate","kplex","relaxed_core_kplex","qc",
         "relaxed_core_qc","enumeration","component_enumeration")
LIMIT=16


def build(family,n,seed):
    salt=seed*1_000_000+n*100+FAMILIES.index(family)
    rng=random.Random(salt); frng=random.Random(salt+90_000_000_000)
    prng=random.Random(salt+91_000_000_000)
    ids=[f"v{i}" for i in range(n)];latent=ids.copy();prng.shuffle(latent)
    width=max(2,n//4);slot=lambda i:i//width;bucket=lambda i:(i%width)*3//width
    t=time.perf_counter_ns()
    e=[];f=[]
    for i,j in combinations(range(n),2):
        pair=latent[i],latent[j]
        if family=="functional" and slot(i)==slot(j) and bucket(i)!=bucket(j):
            f.append(pair);continue
        if family=="functional":connected=slot(i)==slot(j) or rng.random()<.35
        elif family=="sparse":connected=rng.random()<.08
        elif family=="dense":connected=rng.random()<.70
        elif family=="disjoint":connected=slot(i)==slot(j)
        elif family=="multipartite":connected=i//3!=j//3
        else:raise AssertionError
        if connected:e.append(pair)
        elif frng.random()<.15:f.append(pair)
    prng.shuffle(ids)
    generation=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns();g=CompatibilityGraph.from_edges(ids,e,f)
    construction=(time.perf_counter_ns()-t)/1e6
    return g,len(e),len(f),generation,construction


def prepare(g,sb,method):
    if method=="clique":
        r=max_clique(g,sb);op=r.operator
        old=lambda:verify_search_result(g,r,operator=op,budget=sb)
        call=lambda cap:audit_search_result(g,r,operator=op,solver_budget=sb,audit_budget=cap)
        return r,{},old,call
    if method=="hybrid":
        r=hybrid_max_clique(g,sb,policy="always_color")
        old=lambda:verify_hybrid_result(g,r,budget=sb,policy="always_color")
        call=lambda cap:audit_hybrid_result(g,r,solver_budget=sb,audit_budget=cap)
        return r.search,{},old,call
    if method=="root_certificate":
        r=root_certificate_max_clique(g,sb)
        old=lambda:verify_root_certificate(g,r,budget=sb)
        call=lambda cap:audit_root_certificate(g,r,solver_budget=sb,audit_budget=cap)
        return r.search,{},old,call
    if method in ("kplex","qc","relaxed_core_kplex","relaxed_core_qc"):
        kplex=method.endswith("kplex")
        param={"k":3} if kplex else {"numerator":2,"denominator":3}
        if method.startswith("relaxed_core"):
            r=relaxed_core_max(g,sb,**param)
            old=lambda:verify_relaxed_core(g,r,budget=sb,**param)
            call=lambda cap:audit_relaxed_core(g,r,solver_budget=sb,audit_budget=cap,**param)
            return r.search,param,old,call
        fn=max_kplex if kplex else max_quasiclique
        r=fn(g,sb,**param);op=r.operator
        old=lambda:verify_search_result(g,r,operator=op,budget=sb,**param)
        call=lambda cap:audit_search_result(g,r,operator=op,solver_budget=sb,audit_budget=cap,**param)
        return r,param,old,call
    if method=="enumeration":
        r=maximal_cliques(g,sb,degeneracy=False,output_limit=LIMIT)
        old=lambda:verify_enumeration_result(g,r,budget=sb,degeneracy=False,output_limit=LIMIT)
        call=lambda cap:audit_enumeration_result(g,r,solver_budget=sb,audit_budget=cap,degeneracy=False,output_limit=LIMIT)
        return r,{"output_limit":LIMIT},old,call
    if method=="component_enumeration":
        r=component_maximal_cliques(g,sb,output_limit=LIMIT)
        old=lambda:verify_component_enumeration(g,r,budget=sb,output_limit=LIMIT)
        call=lambda cap:audit_component_enumeration(g,r,solver_budget=sb,audit_budget=cap,output_limit=LIMIT)
        return r.result,{"output_limit":LIMIT},old,call
    raise AssertionError


def run():
    assert hashlib.sha256((HERE/"BUDGET_AUDIT_PROTOCOL.md").read_bytes()).hexdigest()==LOCK_HASH
    cells=[];rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for family in FAMILIES:
                g,ne,nf,gen,construction=build(family,n,seed)
                cell=len(cells)
                cells.append([seed,n,family,ne,nf,round(gen,5),round(construction,5)])
                for sb in BUDGETS:
                    for m in METHODS:
                        search,param,old,call=prepare(g,sb,m)
                        old_reserve=(4*n*n+4*n+1)*(LIMIT if "enumeration" in m else 1)
                        safe=worst_case_audit_reserve(n,m,**param)
                        t=time.perf_counter_ns();ok=old();old_ms=(time.perf_counter_ns()-t)/1e6
                        assert ok
                        t=time.perf_counter_ns();r=call(safe);new_ms=(time.perf_counter_ns()-t)/1e6
                        assert r.ok and r.work<=safe,(n,m,safe,r)
                        exact=call(r.work)
                        assert exact.ok and exact.work==r.work
                        under=call(r.work-1)
                        assert not under.ok and under.status=="budget_exhausted" and not under.independently_certified
                        quarter=call(old_reserve//4);sixteenth=call(old_reserve//16)
                        assert quarter.work<=quarter.budget and sixteenth.work<=sixteenth.budget
                        rows.append([cell,sb,m,search.status,search.work,
                                     len(search.witnesses) if "enumeration" in m else len(search.witness),
                                     r.work,safe,old_reserve,int(quarter.ok),int(sixteenth.ok),
                                     int(r.independently_certified),round(old_ms,5),round(new_ms,5)])
    def summary(rr):
        return {"attempts":len(rr),"search_complete":sum(r[3]=="complete" for r in rr),
                "search_budget_cutoff":sum(r[3]=="budget_exhausted" for r in rr),
                "search_output_cap":sum(r[3]=="output_limit" for r in rr),
                "actual_audit_work":sum(r[6] for r in rr),"safe_reserve":sum(r[7] for r in rr),
                "old_shape_reserve":sum(r[8] for r in rr),
                "actual_below_old":sum(r[6]<r[8] for r in rr),
                "safe_below_old":sum(r[7]<r[8] for r in rr),
                "quarter_admitted":sum(r[9] for r in rr),"sixteenth_admitted":sum(r[10] for r in rr),
                "independently_certified":sum(r[11] for r in rr),
                "median_old_ms":round(statistics.median(r[12] for r in rr),5),
                "median_new_ms":round(statistics.median(r[13] for r in rr),5)}
    summaries={}
    for m in ("ALL",)+METHODS:
        for n in (0,)+SIZES:
            rr=[r for r in rows if (m=="ALL" or r[2]==m) and (n==0 or cells[r[0]][1]==n)]
            summaries[f"{m}:{n or 'ALL'}"]=summary(rr)
    d={"scope":"detached audit logical scalar/word units, not ATP or hardware instruction count",
       "protocol_sha256":LOCK_HASH,"summary":summaries,
       "cell_columns":["seed","n","family","edges","forbidden","generation_ms","construction_incl_validation_ms"],
       "cells":cells,"row_columns":["cell","search_budget","method","search_status","search_work",
       "witness_size_or_count","audit_work","new_safe_reserve","old_shape_reserve","quarter_admitted",
       "sixteenth_admitted","independent_optimum","old_audit_ms","new_audit_ms"],"rows":rows}
    (HERE/"BUDGET_AUDIT_BENCHMARK.json").write_text(json.dumps(d,separators=(",",":"))+"\n")
    for m in ("ALL",)+METHODS:print(m,summaries[f"{m}:ALL"])


if __name__=="__main__":
    run()
