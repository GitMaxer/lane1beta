"""Fresh preregistered root-certificate benchmark, all attempted rows retained."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import statistics
import time

try:
    from .operators import CompatibilityGraph
    from .hybrid_clique import hybrid_max_clique,verify_hybrid_result
    from .root_certificate import root_certificate_max_clique,verify_root_certificate
except ImportError:
    from operators import CompatibilityGraph
    from hybrid_clique import hybrid_max_clique,verify_hybrid_result
    from root_certificate import root_certificate_max_clique,verify_root_certificate

HERE=Path(__file__).parent
LOCK_HASH="2fa7add56f06f40e25ebe06a35513d7d3d6a068b3fd4b11aeec2adb30123e7b2"
SEEDS=(3101,3103,3107,3111,3113)
SIZES=(24,48,96,192)
BUDGETS=(8000,40000)
FAMILIES=("sparse","dense","disjoint","multipartite","near_multipartite","planted",
          "functional","functional_disconnected","functional_multipartite")
METHODS=("static","certificate","lazy_groups")


def build(family,n,seed):
    salt=seed*1_000_000+n*100+FAMILIES.index(family)
    rng=random.Random(salt); frng=random.Random(salt+90_000_000_000)
    prng=random.Random(salt+91_000_000_000)
    ids=[f"v{i}" for i in range(n)];latent=ids.copy();prng.shuffle(latent)
    width=n//6
    slot=lambda i:i//width
    bucket=lambda i:(i%width)*3//width
    func=family.startswith("functional")
    t=time.perf_counter_ns()
    e=[];f=[]
    for i,j in combinations(range(n),2):
        pair=latent[i],latent[j]
        if func and slot(i)==slot(j) and bucket(i)!=bucket(j):
            f.append(pair);continue
        if func and slot(i)==slot(j):
            connected=True
        elif family=="sparse":connected=j==i+1 or rng.random()<.06
        elif family=="dense":connected=j==i+1 or rng.random()<.70
        elif family=="disjoint":connected=slot(i)==slot(j)
        elif family=="multipartite":connected=i//3!=j//3
        elif family=="near_multipartite":connected=rng.random()<(.03 if i//3==j//3 else .88)
        elif family=="planted":connected=j<n//5 or rng.random()<.12
        elif family=="functional":connected=rng.random()<.35
        elif family=="functional_disconnected":connected=False
        elif family=="functional_multipartite":connected=True
        else:raise AssertionError
        if connected:e.append(pair)
        elif frng.random()<.15:f.append(pair)
    prng.shuffle(ids)
    generation=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns()
    groups=tuple(tuple(tuple(latent[i] for i in range(n) if slot(i)==s and bucket(i)==b)
                        for b in range(3)) for s in range(6)) if func else ()
    proposal_generation=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns()
    g=CompatibilityGraph.from_edges(ids,e,f)
    construction=(time.perf_counter_ns()-t)/1e6
    biggest=max(sum(bucket(i)==b for i in range(width)) for b in range(3))
    truth={"disjoint":width,"multipartite":n//3,"functional_disconnected":biggest,
           "functional_multipartite":6*biggest}.get(family)
    return g,groups,truth,len(e),len(f),generation,proposal_generation,construction


def run():
    assert hashlib.sha256((HERE/"ROOT_CERT_PROTOCOL.md").read_bytes()).hexdigest()==LOCK_HASH
    cells=[];rows=[]
    for seed in SEEDS:
        for n in SIZES:
            for family in FAMILIES:
                g,groups,truth,ne,nf,gen,pg,construction=build(family,n,seed)
                cell=len(cells)
                cells.append([seed,n,family,truth,ne,nf,round(gen,5),round(pg,5),round(construction,5)])
                for b in BUDGETS:
                    for m in METHODS:
                        if m=="static":
                            call=lambda:hybrid_max_clique(g,b,policy="always_color")
                            verify=lambda r:verify_hybrid_result(g,r,budget=b,policy="always_color")
                        else:
                            gs=groups if m=="lazy_groups" else ()
                            lazy=m=="lazy_groups"
                            call=lambda:root_certificate_max_clique(g,b,groups=gs,lazy_groups=lazy)
                            verify=lambda r:verify_root_certificate(g,r,budget=b,groups=gs,lazy_groups=lazy)
                        t=time.perf_counter_ns();r=call();ms=(time.perf_counter_ns()-t)/1e6
                        assert r==call()
                        t=time.perf_counter_ns();assert verify(r),(family,n,seed,b,m,r)
                        vms=(time.perf_counter_ns()-t)/1e6
                        s=r.search
                        if m=="static":
                            ind=int(len(s.witness)==g.size);upper=g.size;extra=[None]*7
                        else:
                            ind=int(r.independently_certified);upper=r.independent_upper
                            extra=[r.capture_work,r.group_inspection_work,r.group_validation_work,
                                   int(r.group_attempted),int(r.group_used),
                                   len(r.proof.elimination_rounds),len(r.proof.color_order)]
                        if truth is not None:
                            assert len(s.witness)<=truth<=s.upper_bound<=upper
                            if s.complete or ind:assert len(s.witness)==truth
                        rows.append([cell,b,m,int(s.complete),len(s.witness),s.upper_bound,s.work,
                        ind,upper,round(ms,5),round(vms,5)]+extra)
    def summary(rr):
        return {"attempts":len(rr),"complete":sum(r[3] for r in rr),"witness_sum":sum(r[4] for r in rr),
                "work_sum":sum(r[6] for r in rr),"independent_optimum":sum(r[7] for r in rr),
                "median_ms":round(statistics.median(r[9] for r in rr),5),
                "capture_work_sum":sum(r[11] or 0 for r in rr),
                "inspection_work_sum":sum(r[12] or 0 for r in rr),
                "validation_work_sum":sum(r[13] or 0 for r in rr),
                "group_attempted":sum(r[14] or 0 for r in rr),"group_used":sum(r[15] or 0 for r in rr)}
    summaries={};paired={}
    by={(r[0],r[1],r[2]):r for r in rows}
    for family in ("ALL",)+FAMILIES:
        for m in METHODS:
            rr=[r for r in rows if r[2]==m and (family=="ALL" or cells[r[0]][2]==family)]
            summaries[f"{m}:{family}"]=summary(rr)
            for base in (("static",) if m=="certificate" else ("static","certificate") if m=="lazy_groups" else ()):
                bb=[by[r[0],r[1],base] for r in rr]
                wins=sum((r[3],r[4])>(b[3],b[4]) for r,b in zip(rr,bb))
                losses=sum((r[3],r[4])<(b[3],b[4]) for r,b in zip(rr,bb))
                paired[f"{m}:{base}:{family}"]={
                    "win":wins,"tie":len(rr)-wins-losses,"loss":losses,
                    "independent_upper_improved":sum(r[8]<b[8] for r,b in zip(rr,bb)),
                    "independent_upper_worse":sum(r[8]>b[8] for r,b in zip(rr,bb))}
    d={"scope":"detached bounded compatibility search, charged work not physical ATP",
       "protocol_sha256":LOCK_HASH,"summary":summaries,"paired":paired,
       "cell_columns":["seed","n","family","known_max","edges","forbidden","graph_generation_ms",
                       "group_proposal_generation_ms","construction_incl_validation_ms"],"cells":cells,
       "row_columns":["cell","budget","method","complete","size","upper_bound","work",
           "independent_optimum","independent_upper","ms","verify_ms","capture_work",
           "group_inspection_work","group_validation_work","group_attempted","group_used",
           "elimination_rounds","retained_color_vertices"],"rows":rows}
    (HERE/"ROOT_CERT_BENCHMARK.json").write_text(json.dumps(d,separators=(",",":"))+"\n")
    for m in METHODS:print(m,summaries[f"{m}:ALL"])
    print("paired",paired["certificate:static:ALL"],paired["lazy_groups:certificate:ALL"])


if __name__=="__main__":
    run()
