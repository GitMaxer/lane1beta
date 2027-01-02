"""Fresh preregistered equal-budget relaxed hypotheses comparison."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import statistics
import time

try:
    from .operators import CompatibilityGraph,max_kplex,max_quasiclique,verify_search_result
    from .relaxed_core import relaxed_core_max,verify_relaxed_core
except ImportError:
    from operators import CompatibilityGraph,max_kplex,max_quasiclique,verify_search_result
    from relaxed_core import relaxed_core_max,verify_relaxed_core

HERE=Path(__file__).parent
LOCK_HASH="9dcae74e73aaec24103e12db35e5185362608b50b6edcc2ed4dda219af040c77"
SEEDS=(4101,4103,4107,4111,4113)
SIZES=(16,32,64,128)
BUDGETS=(8000,40000)
FAMILIES=("sparse","dense","near_complete","planted","disjoint","two_star","functional")
PARAMS={"k2":{"k":2},"k3":{"k":3},"qc12":{"numerator":1,"denominator":2},
        "qc23":{"numerator":2,"denominator":3}}
METHODS=("reference","seeded","pruned")


def build(family,n,seed):
    salt=seed*1_000_000+n*100+FAMILIES.index(family)
    rng=random.Random(salt); frng=random.Random(salt+90_000_000_000)
    prng=random.Random(salt+91_000_000_000)
    ids=[f"v{i}" for i in range(n)];latent=ids.copy();prng.shuffle(latent)
    width=n//4;slot=lambda i:i//width;bucket=lambda i:(i%width)*3//width
    t=time.perf_counter_ns()
    e=[];f=[]
    for i,j in combinations(range(n),2):
        pair=latent[i],latent[j]
        if family=="functional" and slot(i)==slot(j) and bucket(i)!=bucket(j):
            f.append(pair);continue
        if family=="functional":connected=slot(i)==slot(j) or rng.random()<.35
        elif family=="sparse":connected=rng.random()<.07
        elif family=="dense":connected=rng.random()<.70
        elif family=="near_complete":connected=rng.random()<.92
        elif family=="planted":connected=j<n//4 or rng.random()<.10
        elif family=="disjoint":connected=slot(i)==slot(j)
        elif family=="two_star":
            connected=(i==0 and j<n//2) or (i==n//2) or (i==0 and j==n//2)
        else:raise AssertionError
        if connected:e.append(pair)
        elif frng.random()<.20:f.append(pair)
    prng.shuffle(ids)
    generation=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns();g=CompatibilityGraph.from_edges(ids,e,f)
    construction=(time.perf_counter_ns()-t)/1e6
    return g,len(e),len(f),generation,construction


def exact16(g):
    """Independent exhaustive subset enumeration; no seed/reduction/branch."""
    truth={key:0 for key in PARAMS}
    for size in range(g.size,0,-1):
        for subset in combinations(range(g.size),size):
            mask=sum(2**i for i in subset)
            if any(g.forbidden[i]&mask for i in subset):continue
            mindegree=min((g.rows[i]&mask).bit_count() for i in subset)
            for key,condition in (("k2",mindegree>=size-2),("k3",mindegree>=size-3),
                  ("qc12",2*mindegree>=size-1),("qc23",3*mindegree>=2*(size-1))):
                if condition and not truth[key]:truth[key]=size
        if all(truth.values()):break
    return truth


def run():
    assert hashlib.sha256((HERE/"RELAXED_CORE_PROTOCOL.md").read_bytes()).hexdigest()==LOCK_HASH
    cells=[];rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for family in FAMILIES:
                g,ne,nf,gen,construction=build(family,n,seed)
                truth=exact16(g) if n==16 else {}
                if family=="disjoint":
                    # For multiple disconnected components any k-plex has
                    # t<=2(k−1); width>=4 for tested k2,k3. QC gamma>=.5
                    # cannot span disjoint components. A full local clique
                    # attains width, so known exact optima for all params.
                    for p in PARAMS:
                        assert p not in truth or truth[p]==n//4
                        truth[p]=n//4
                cell=len(cells)
                cells.append([seed,n,family,truth,ne,nf,round(gen,5),round(construction,5)])
                for b in BUDGETS:
                    for p,param in PARAMS.items():
                        for m in METHODS:
                            if m=="reference":
                                fn=max_kplex if p.startswith("k") else max_quasiclique
                                op="max_kplex" if p.startswith("k") else "max_quasiclique"
                                call=lambda:fn(g,b,**param)
                                verify=lambda r:verify_search_result(g,r,operator=op,budget=b,**param)
                            else:
                                call=lambda:relaxed_core_max(g,b,mode=m,**param)
                                verify=lambda r:verify_relaxed_core(g,r,budget=b,mode=m,**param)
                            t=time.perf_counter_ns();r=call();ms=(time.perf_counter_ns()-t)/1e6
                            assert r==call()
                            t=time.perf_counter_ns();assert verify(r),(family,n,seed,b,p,m,r)
                            vms=(time.perf_counter_ns()-t)/1e6
                            if m=="reference":s=r;extra=[None]*7
                            else:
                                s=r.search
                                extra=[r.seed_work,r.seed_size,r.reduction_work,r.degree_removed,
                                       r.allowance_removed,r.rejected_branches,r.nodes]
                            assert s.epistemic_kind=="hypothesis"
                            if p in truth:
                                assert len(s.witness)<=truth[p]<=s.upper_bound
                                if s.complete:assert len(s.witness)==truth[p]
                            rows.append([cell,b,p,m,int(s.complete),len(s.witness),s.upper_bound,s.work,
                                 len(s.missing_pairs),round(ms,5),round(vms,5)]+extra)
    def summary(rr):
        return {"attempts":len(rr),"complete":sum(r[4] for r in rr),"witness_sum":sum(r[5] for r in rr),
                "work_sum":sum(r[7] for r in rr),"missing_pairs_sum":sum(r[8] for r in rr),
                "median_ms":round(statistics.median(r[9] for r in rr),5),
                "seed_work_sum":sum(r[11] or 0 for r in rr),
                "reduction_work_sum":sum(r[13] or 0 for r in rr),
                "degree_removed":sum(r[14] or 0 for r in rr),
                "allowance_removed":sum(r[15] or 0 for r in rr),
                "rejected_branches":sum(r[16] or 0 for r in rr)}
    summaries={};paired={}
    by={(r[0],r[1],r[2],r[3]):r for r in rows}
    for family in ("ALL",)+FAMILIES:
        for p in PARAMS:
            for m in METHODS:
                rr=[r for r in rows if r[2]==p and r[3]==m and (family=="ALL" or cells[r[0]][2]==family)]
                summaries[f"{p}:{m}:{family}"]=summary(rr)
                for base in (("reference",) if m=="seeded" else ("reference","seeded") if m=="pruned" else ()):
                    bb=[by[r[0],r[1],r[2],base] for r in rr]
                    wins=sum((r[4],r[5])>(b[4],b[5]) for r,b in zip(rr,bb))
                    losses=sum((r[4],r[5])<(b[4],b[5]) for r,b in zip(rr,bb))
                    paired[f"{p}:{m}:{base}:{family}"]={
                        "win":wins,"tie":len(rr)-wins-losses,"loss":losses}
    known=[r for r in rows if r[2] in cells[r[0]][3]]
    data={"scope":"detached bounded compatibility hypotheses, charged work not physical ATP",
          "protocol_sha256":LOCK_HASH,"summary":summaries,"paired":paired,
          "known_truth_rows":len(known),"known_truth_complete_rows":sum(r[4] for r in known),
          "cell_columns":["seed","n","family","known_truth","edges","forbidden","generation_ms","construction_incl_validation_ms"],
          "cells":cells,"row_columns":["cell","budget","parameter","method","complete","size","upper_bound",
                  "work","missing_pairs","ms","verify_ms","seed_work","seed_size","reduction_work",
                  "degree_removed","allowance_removed","rejected_branches","nodes"],"rows":rows}
    (HERE/"RELAXED_CORE_BENCHMARK.json").write_text(json.dumps(data,separators=(",",":"))+"\n")
    for p in PARAMS:
        for m in METHODS:print(p,m,summaries[f"{p}:{m}:ALL"])
        print("paired",paired[f"{p}:pruned:reference:ALL"],paired[f"{p}:pruned:seeded:ALL"])
    print("known",len(known),sum(r[4] for r in known))


if __name__=="__main__":
    run()
