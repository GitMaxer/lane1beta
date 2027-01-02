"""Fresh actual nested AND/OR evidence schedule optimizer comparisons."""
import argparse
import json
from pathlib import Path
from statistics import median

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .proofs import Query
from .benchmark_nested_evidence_obligations import args_for,fixture as repair_fixture
from .nested_source_fused import qualify_nested_sources_once
from .nested_evidence_schedule import schedule_nested_evidence,EvidenceTarget


def fixture(c,seed,kind,n,stable=True):
    if kind in ("shared_heads","revalidation"):
        return repair_fixture(c,seed,"blocked_sibling",n,stable)
    facts=[];entities={"a":"N","b":"N"};q=Query("a","h")
    def f(key,x,p,y,g,scope="scope"):facts.append(c.Fact(key,scope,x,p,y,g))
    if kind=="pairwise":
        roles=(c.Role("h","N","N",True),c.Role("r","N","N",True))
        for i in range(n):f("head"+str(i),"a","h","a",f"head{i}")
        f("body","a","r","a","fit")
        f("training","a","r","a","fit-data","fit")
        w=c.Map(entities,roles,tuple(facts));pins=(("fit",w.scope_versions["fit"]),)
        laws=(c.Law("repeat",("r","r"),"h",sources=("fit",),fit_versions=pins),)
        return w,laws,q
    vals=tuple(f"v{i}" for i in range(n));entities.update({v:"N" for v in vals})
    if kind in ("disjoint_or","weighted"):
        roles=tuple(c.Role(p,"N","N",False) for p in ("h","r","s"))
        for i,v in enumerate(vals):
            f(f"h{i}","a","h",v,f"head{i}")
            f(f"r{i}","a","r",v,"fit-r")
            f(f"s{i}","a","s",v,"fit-s")
        f("training","a","r","b","fit-data","fit")
        w=c.Map(entities,roles,tuple(facts));pins=(("fit",w.scope_versions["fit"]),)
        laws=(c.Law("Lr",("r",),"h",sources=("fit-r",),fit_versions=pins),
              c.Law("Ls",("s",),"h",sources=("fit-s",),fit_versions=pins))
        return w,laws,q
    # Common actual prefix repair across distinct nonfunctional known values.
    roles=(c.Role("h","N","N",False),c.Role("m","N","N",True),
           c.Role("r","N","N",True),c.Role("t","N","N",False))
    f("common","a","r","b","fit-r")
    for i,v in enumerate(vals):
        f(f"h{i}","a","h",v,f"head{i}");f(f"t{i}","b","t",v,"fit-t")
    f("training","a","r","b","fit-data","fit")
    w=c.Map(entities,roles,tuple(facts));pins=(("fit",w.scope_versions["fit"]),)
    laws=(c.Law("outer",("m","t"),"h",sources=("fit-t",),fit_versions=pins),
          c.Law("prefix",("r",),"m",sources=("fit-r",),fit_versions=pins))
    return w,laws,q


def oracle(planner,cap,targets,include_revalidation):
    """Independent exhaustive feasible count vectors, not union-plan search."""
    weights=({(r.object,r.mode,r.head_group):1 for r in planner.routes if r.alternatives}
             if targets is None else {(t.object,t.mode,t.head_group):t.utility for t in targets})
    routes={};maximum={}
    for r in planner.routes:
        k=r.object,r.mode,r.head_group
        if k not in weights:continue
        opts=[]
        for p in r.alternatives:
            if p.requires_fit_revalidation and not include_revalidation:continue
            req={(x.kind,x.proposition):x.observation_count for x in p.requirements}
            if sum(req.values())>cap:continue
            opts.append(req)
            for x,n in req.items():maximum[x]=max(maximum.get(x,0),n)
        if opts:routes[k]=opts
    keys=sorted(maximum);best=(0,0,())
    counts={}
    def explore(i,remaining):
        nonlocal best
        if i==len(keys):
            cost=cap-remaining
            gain=sum(weights[k] for k,opts in routes.items() if any(all(counts.get(x,0)>=n for x,n in p.items()) for p in opts))
            if gain>best[0] or gain==best[0] and cost<=best[1]:
                ids=tuple((k,j) for k in keys for j in range(1,counts.get(k,0)+1))
                if gain>best[0] or cost<best[1] or ids<best[2]:best=(gain,cost,ids)
            return
        k=keys[i]
        for n in range(min(remaining,maximum[k])+1):
            if n:counts[k]=n
            else:counts.pop(k,None)
            explore(i+1,remaining-n)
        counts.pop(k,None)
    explore(0,cap)
    return best


def verify_union(c,binding,w,laws,q,result,seed,pairwise):
    facts=[];head_groups={};i=0
    for req in result.selected:
        for j in range(req.observation_count):
            g=f"external-scheduled-{seed}-{i}"
            assert g not in result.fresh_groups_distinct_from and all(f.source!=g for f in w.facts)
            p=req.proposition
            facts.append(c.Fact(f"external-scheduled-{seed}-{i}","scope",p.subject,p.predicate,p.object,g))
            if req.kind!="independently_reobserve_premise":head_groups.setdefault(p.object,[]).append(g)
            i+=1
    revised=w.revise(add=tuple(facts));kw,_=args_for(binding,revised,laws)
    r=qualify_nested_sources_once(revised,q,total_work_units=1000000,pairwise_distinct_leaves=pairwise,**kw)
    if result.requires_external_fit_revalidation:
        assert not r.complete_negative_diagnostics;return "stale_refused"
    assert r.complete_negative_diagnostics
    got={(x.object,x.head_group):x.status for x in r.diagnostic.candidates}
    for x in result.covered:
        t=x.target
        if t.mode=="existing_head_group":assert got[t.object,t.head_group]=="independent_conditional"
        else:assert any(got.get((t.object,g))=="independent_conditional" for g in head_groups[t.object])
    return "all_covered_routes_supported"


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--hkb-core",required=True);parser.add_argument("--json",required=True)
    parser.add_argument("--seeds",type=int,default=6);args=parser.parse_args()
    c=load_core(args.hkb_core);binding=bind_hkb_read(c.read)
    caps=(8192,16384,32768,65536,262144,1000000,10000000)
    methods=("exact_union","components","greedy")
    rows=[];fixtures=oracle_count=external=stale=wrong=parity=0;shared_naive=shared_selected=0
    kinds=("shared_heads","disjoint_or","shared_prefix","pairwise","revalidation","weighted")
    for i,kind in enumerate(kinds):
        for j in range(args.seeds):
            seed=85200+i*100+j;n=(2,4,8)[j%3]
            w,laws,q=fixture(c,seed,kind,n,stable=kind!="revalidation")
            pairwise=kind=="pairwise";include=kind=="revalidation" and j%2==1
            targets=None
            if kind=="weighted":
                targets=tuple(EvidenceTarget(f"v{k}","existing_head_group",f"head{k}",k+1) for k in range(n))
            kw,common=args_for(binding,w,laws);fixtures+=1
            for obs in (1,2,4,6):
                # Oracle uses the actual complete independently verified
                # frontier from a fresh unrestricted current schedule only for
                # available plan inventory, not producer optimizer states.
                reference=schedule_nested_evidence(w,q,total_work_units=10000000,observation_budget=obs,
                        method="components",targets=targets,include_revalidation=include,
                        pairwise_distinct_leaves=pairwise,**kw)
                assert reference.planner.complete_frontier and reference.planner.frontier_independently_verified
                truth=oracle(reference.planner,obs,targets,include);oracle_count+=1
                full={}
                for cap in caps:
                    for method in methods:
                        if common>cap:
                            rows.append(dict(kind=kind,n=n,obs=obs,cap=cap,method=method,complete=0,optimal=0,
                                 gain=0,cost=0,work=cap,planning_work=0,schedule_work=0,states=0));continue
                        r=schedule_nested_evidence(w,q,total_work_units=cap-common,observation_budget=obs,
                                method=method,targets=targets,include_revalidation=include,
                                pairwise_distinct_leaves=pairwise,**kw)
                        assert r.work_units+common<=cap and not r.hkb_support_qualified and not r.execution_permitted and not r.write_permitted
                        good=int(r.final_current_pin_verified);opt=int(r.optimal)
                        if good:
                            assert r.conditional_utility<=truth[0] and r.observation_count<=obs
                            if opt:assert (r.conditional_utility,r.observation_count)==truth[:2],(kind,j,obs,method,truth,r)
                        rows.append(dict(kind=kind,n=n,obs=obs,cap=cap,method=method,complete=good,optimal=opt,
                            gain=r.conditional_utility,cost=r.observation_count,work=r.work_units+common,
                            planning_work=r.planning_work,schedule_work=r.schedule_work,states=r.search_states))
                        if cap==10000000:full[method]=r
                a,b=full["exact_union"],full["components"]
                if a.optimal and b.optimal:
                    parity+=1
                    assert (a.conditional_utility,a.observation_count,a.selected)==(
                            b.conditional_utility,b.observation_count,b.selected)
                if b.final_current_pin_verified and b.covered:
                    routes={(x.object,x.mode,x.head_group):x for x in b.planner.routes}
                    naive=sum(routes[x.target.object,x.target.mode,x.target.head_group].alternatives[x.alternative_index].external_observation_count
                              for x in b.covered)
                    shared_naive+=naive;shared_selected+=b.observation_count
                    if obs==4:
                        v=verify_union(c,binding,w,laws,q,b,seed,pairwise)
                        if v=="all_covered_routes_supported":external+=1
                        else:stale+=1
    summary=[]
    for kind in (*kinds,"ALL"):
        for obs in (1,2,4,6,"ALL"):
            for cap in caps:
                for method in methods:
                    sub=[r for r in rows if r["cap"]==cap and r["method"]==method and
                         (kind=="ALL" or r["kind"]==kind) and (obs=="ALL" or r["obs"]==obs)]
                    if not sub:continue
                    success=[r for r in sub if r["complete"]]
                    summary.append(dict(kind=kind,obs=obs,cap=cap,method=method,attempts=len(sub),
                       complete=len(success),optimal=sum(r["optimal"] for r in sub),gain=sum(r["gain"] for r in sub),
                       cost=sum(r["cost"] for r in sub),median_work=median(r["work"] for r in sub),
                       median_complete_work=median(r["work"] for r in success) if success else None,
                       median_planning_work=median(r["planning_work"] for r in sub),
                       median_schedule_work=median(r["schedule_work"] for r in sub),
                       median_states=median(r["states"] for r in sub)))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,fixtures=fixtures,independent_count_vector_oracles=oracle_count,
                full_exact_factored_parity=parity,equal_total_runs=len(rows),wrong_definitive=wrong,
                synthetic_scheduled_union_supported=external,synthetic_revalidation_stale_refused=stale,
                summed_separate_observation_counts=shared_naive,actual_shared_union_observation_counts=shared_selected,
                scope="Actual immutable pinned HKB, strict independently complete nested obligation planner and bounded explicit route utility. Exact count-vector oracle; synthetic actual external union revisions only.",
                limits="Unit external observation count, prefix atoms encode same-proposition multiplicity. OR coverage once per explicit route, shared AND union=max count, no auto observation/source/law action. Full exact union vs connected-component Pareto and greedy; common entire planner and caller authorization/issue/final pin charged. Fit revalidation excluded immediate by default; explicit include flagged and actual revised stale refusal. No HKB/native support authority.",summary=summary)
    Path(args.json).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items()if k!="summary"},indent=2))
    print(json.dumps([r for r in summary if r["kind"]=="ALL" and r["obs"]=="ALL"],indent=2))


if __name__=="__main__":main()
