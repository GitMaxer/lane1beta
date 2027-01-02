"""Fresh actual connected common prerequisite factoring vs strong schedulers."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .proofs import Query
from .benchmark_nested_evidence_obligations import args_for,fixture as repair_fixture
from .benchmark_nested_evidence_schedule import oracle,verify_union
from .nested_evidence_schedule import schedule_nested_evidence,EvidenceTarget


def fixture(c,seed,kind,n,stable=True):
    if kind=="shared_heads":return repair_fixture(c,seed,"blocked_sibling",n,stable)
    facts=[];entities={"a":"N","b":"N"};vals=tuple(f"v{i}" for i in range(n));entities.update({v:"N" for v in vals})
    q=Query("a","h")
    def f(key,x,p,y,g,scope="scope"):facts.append(c.Fact(key,scope,x,p,y,g))
    pair=kind=="strict_prefix"
    # Two repeated actual r propositions in pairwise case; two independent
    # future observations of the SAME proposition are mandatory prefix atoms.
    roles=(c.Role("h","N","N",False),c.Role("m","N","N",True),c.Role("r","N","N",True),
           c.Role("t","N","N",False),c.Role("s","N","N",False),c.Role("u","N","N",False),
           c.Role("v","N","N",False))
    anchor="a" if pair else "b"
    f("common-prefix","a","r",anchor,"fit-r")
    for i,val in enumerate(vals):
        f(f"h{i}","a","h",val,f"head{i}")
        if kind=="common_only" and i==0:
            f(f"t{i}",anchor,"t",val,"safe-t")
        else:
            f(f"s{i}",anchor,"s",val,"fit-s");f(f"u{i}",anchor,"u",val,"fit-u")
        if kind=="connected_no_common":
            f(f"v{i}","a","v",val,"fit-v")
    if stable:f("training","a","r","b","training-group","fit")
    w=c.Map(entities,roles,tuple(facts));scope="fit" if stable else "scope"
    pins=((scope,w.scope_versions[scope]),)
    laws=(c.Law("outer",("m","t"),"h",fit_versions=pins),
          c.Law("prefix",("r","r") if pair else ("r",),"m",sources=("fit-r",),fit_versions=pins),
          c.Law("S",("s",),"t",sources=("fit-s",),fit_versions=pins),
          c.Law("U",("u",),"t",sources=("fit-u",),fit_versions=pins))
    if kind=="connected_no_common":laws+=(c.Law("alternative",("v",),"h",sources=("fit-v",),fit_versions=pins),)
    return w,laws,q


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--hkb-core",required=True);parser.add_argument("--json",required=True)
    parser.add_argument("--seeds",type=int,default=5);args=parser.parse_args()
    c=load_core(args.hkb_core);binding=bind_hkb_read(c.read)
    caps=(8192,16384,32768,65536,262144,1000000,10000000)
    methods=("exact_union","components","factored_components","greedy")
    rows=[];fixtures=oracle_count=external=stale=wrong=parity=0;shared_naive=shared_selected=0
    kinds=("shared_heads","prefix_or","common_only","strict_prefix","connected_no_common","revalidation")
    for i,kind in enumerate(kinds):
        for j in range(args.seeds):
            seed=87200+i*100+j;n=(2,4,8)[j%3];stable=kind!="revalidation"
            w,laws,q=fixture(c,seed,kind,n,stable)
            pairwise=kind=="strict_prefix";include=kind=="revalidation" and j%2==1
            targets=None
            if j%3==2 and kind not in ("shared_heads",):
                # Explicit heterogeneous user utility for actual existing head
                # group targets, not a fabricated success probability.
                targets=tuple(EvidenceTarget(f"v{k}","existing_head_group",f"head{k}",k+1) for k in range(n))
            kw,common=args_for(binding,w,laws);fixtures+=1
            for obs in (1,2,4,6):
                reference=schedule_nested_evidence(w,q,total_work_units=10000000,observation_budget=obs,
                        method="factored_components",targets=targets,include_revalidation=include,
                        pairwise_distinct_leaves=pairwise,**kw)
                assert reference.planner.complete_frontier and reference.planner.frontier_independently_verified
                truth=oracle(reference.planner,obs,targets,include);oracle_count+=1
                full={}
                for cap in caps:
                    for method in methods:
                        if common>cap:
                            rows.append(dict(kind=kind,n=n,obs=obs,cap=cap,method=method,complete=0,optimal=0,
                                 gain=0,cost=0,work=cap,planning_work=0,schedule_work=0,states=0,
                                 mandatory=0,splits=0));continue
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
                            planning_work=r.planning_work,schedule_work=r.schedule_work,states=r.search_states,
                            mandatory=r.mandatory_atoms_factored,splits=r.factor_splits))
                        if cap==10000000:full[method]=r
                a,b,z=full["exact_union"],full["components"],full["factored_components"]
                if a.optimal and b.optimal and z.optimal:
                    parity+=1
                    assert (a.conditional_utility,a.observation_count,a.selected)==(
                            b.conditional_utility,b.observation_count,b.selected)==(
                            z.conditional_utility,z.observation_count,z.selected)
                if z.final_current_pin_verified and z.covered:
                    routes={(x.object,x.mode,x.head_group):x for x in z.planner.routes}
                    naive=sum(routes[x.target.object,x.target.mode,x.target.head_group].alternatives[x.alternative_index].external_observation_count
                              for x in z.covered)
                    shared_naive+=naive;shared_selected+=z.observation_count
                    if obs==4:
                        v=verify_union(c,binding,w,laws,q,z,seed,pairwise)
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
                       median_states=median(r["states"] for r in sub),mandatory_atoms=sum(r["mandatory"] for r in sub),
                       factor_splits=sum(r["splits"] for r in sub)))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,fixtures=fixtures,independent_count_vector_oracles=oracle_count,
                full_exact_components_factored_parity=parity,equal_total_runs=len(rows),wrong_definitive=wrong,
                synthetic_scheduled_union_supported=external,synthetic_revalidation_stale_refused=stale,
                summed_separate_observation_counts=shared_naive,actual_shared_union_observation_counts=shared_selected,
                scope="Actual immutable pinned HKB, current independently complete nested evidence plans. Exact mandatory common prerequisite factoring, preserving source-group repair multiplicity and zero/no-pay option.",
                limits="Per component, intersection of all eligible alternative prefix-atom masks is mandatory for any covered route. Pay once, solve disconnected residual components, allow no-pay. Empty residual alternative only covered after required common paid. Actual complete same-call planner+pin cost charged equally. Exact flat union/component/factored vs greedy; independent exhaustive count vector, actual synthetic external union revisions, fit stale gating. No HKB/native execution/support authority.",summary=summary)
    Path(args.json).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items()if k!="summary"},indent=2))
    print(json.dumps([r for r in summary if r["kind"]=="ALL" and r["obs"]=="ALL"],indent=2))


if __name__=="__main__":main()
