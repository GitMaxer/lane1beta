"""Fresh irrelevant-source-heavy nested obligations, exact projected quotient."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
from statistics import median

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .nested_evidence_obligations import plan_nested_evidence,ObligationBudget
from .nested_source_independence import IndependenceBudget
from .benchmark_nested_evidence_obligations import args_for,verify_external_plan
from .test_nested_evidence_obligations import oracle_plans,normalized
from .proofs import Query

OB=ObligationBudget(max_groups=512,max_claims=1024,max_states_per_bucket=4096,max_states=65536,
                    max_nodes=65536,max_plans=4096)
IB=IndependenceBudget(max_groups=512,max_states_per_bucket=4096,max_states=65536,max_nodes=65536,max_witness_nodes=65536)


def fixture(c,seed,nheads,noise,kind,stable):
    rng=random.Random(seed)
    roles=tuple(c.Role(p,"N","N",True) for p in ("h","m","t","r","s","u","g","v"))
    entities={x:"N" for x in "abcdefg"}
    headgroups=tuple("fit-o" if j==0 else f"head{j}" for j in range(nheads))
    fit=("fit-o","fit-i","fit-t","fit-alt")
    facts=[]
    def f(key,x,p,y,g,scope="scope"):facts.append(c.Fact(key,scope,x,p,y,g))
    for j,g in enumerate(headgroups):f("head-"+str(j),"a","h","d",g)
    f("head-dup","a","h","d",headgroups[-1])
    for p,x,y in (("r","a","b"),("s","b","c"),("u","c","d"),("g","a","e"),("v","a","c")):
        pool=headgroups+fit
        if kind=="sibling_blocked" and p in ("s","v"):
            groups=("fit-t",) # all m paths require sibling fit group
        elif kind=="guard_blocked" and p=="g":
            groups=("fit-o",) # all guards tainted by actual selected outer fit
        elif kind=="relevant_only":
            groups=tuple(rng.choice(pool) for _ in range(1+noise))
        else:
            groups=(rng.choice(pool),)+tuple(f"irrelevant-{seed}-{p}-{j}" for j in range(noise))
        for j,g in enumerate(groups):f(f"{p}-{j}",x,p,y,g)
    if stable:f("fit-observation","a","r","b","training-group","fit")
    w=c.Map(entities,roles,tuple(facts));scope="fit" if stable else "scope"
    pins=((scope,w.scope_versions[scope]),)
    laws=(c.Law("outer",("m","t"),"h",sources=("fit-o",),fit_versions=pins),
          c.Law("inner",("r","s"),"m",("g","e"),("fit-i",),pins),
          c.Law("alt",("v",),"m",("g","e"),("fit-alt",),pins),
          c.Law("sibling",("u",),"t",sources=("fit-t",),fit_versions=pins))
    return w,laws,Query("a","h")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--hkb-core",required=True);parser.add_argument("--json",required=True)
    parser.add_argument("--seeds",type=int,default=3);args=parser.parse_args()
    c=load_core(args.hkb_core);binding=bind_hkb_read(c.read)
    caps=(4096,8192,16384,32768,65536,262144,1000000,10000000)
    modes=("shared_frontier","repeated_frontier","projected_shared_frontier","projected_repeated_frontier")
    rows=[];fixtures=verified=oracle_checks=plans=external=stale=wrong=0
    for heads in (1,4,8,16):
        for noise in (0,2,4):
            for i,kind in enumerate(("sibling_blocked","guard_blocked","relevant_only")):
                for j in range(args.seeds):
                    seed=83100+heads*1000+noise*100+i*10+j
                    w,laws,q=fixture(c,seed,heads,noise,kind,stable=bool(j%2==0))
                    exclude=("head1",) if j%2==0 else ()
                    kw,common=args_for(binding,w,laws);fixtures+=1
                    truth=oracle_plans(w,laws,q,exclude,False);oracle_checks+=1
                    full={}
                    for cap in caps:
                        for mode in modes:
                            if common>cap:
                                rows.append(dict(heads=heads,noise=noise,kind=kind,cap=cap,mode=mode,complete=0,
                                     work=cap,source_work=0,planning_work=0,frontier_work=0,witness_work=0,plans=0));continue
                            r=plan_nested_evidence(w,q,total_work_units=cap-common,mode=mode,caller_exclusions=exclude,
                                         pairwise_distinct_leaves=False,verify_frontier=True,
                                         frontier_verification_mode="projected",obligation_budget=OB,
                                         independence_budget=IB,**kw)
                            assert r.work_units+common<=cap and not r.execution_permitted and not r.write_permitted
                            good=0;np=0
                            if r.complete_frontier:
                                assert r.frontier_independently_verified
                                assert normalized(r)==truth,(heads,noise,kind,j,mode)
                                good=1;np=sum(len(x.alternatives) for x in r.routes)
                            rows.append(dict(heads=heads,noise=noise,kind=kind,cap=cap,mode=mode,complete=good,
                                work=r.work_units+common,source_work=r.source_work,planning_work=r.planning_work,
                                frontier_work=r.frontier_verification_work,witness_work=r.witness_work,plans=np))
                            if cap==10000000:full[mode]=r
                    a=full["projected_shared_frontier"];b=full["projected_repeated_frontier"]
                    if a.complete_frontier and b.complete_frontier:
                        verified+=1
                        assert normalized(a)==normalized(b)
                        plans+=sum(len(x.alternatives) for x in a.routes)
                        route=next((x for x in a.routes if x.alternatives),None)
                        if route:
                            v=verify_external_plan(c,binding,w,laws,q,route,route.alternatives[0],exclude,False,seed)
                            if v=="externally_supported":external+=1
                            elif v=="stale_refused":stale+=1
    summary=[]
    for heads in (1,4,8,16,"ALL"):
        for noise in (0,2,4,"ALL"):
            for kind in ("sibling_blocked","guard_blocked","relevant_only","ALL"):
                for cap in caps:
                    for mode in modes:
                        sub=[r for r in rows if r["cap"]==cap and r["mode"]==mode and
                            (heads=="ALL" or r["heads"]==heads) and (noise=="ALL" or r["noise"]==noise)
                            and (kind=="ALL" or r["kind"]==kind)]
                        if not sub:continue
                        success=[r for r in sub if r["complete"]]
                        summary.append(dict(heads=heads,noise=noise,kind=kind,cap=cap,mode=mode,attempts=len(sub),
                            complete=len(success),plans=sum(r["plans"] for r in sub),median_work=median(r["work"] for r in sub),
                            median_complete_work=median(r["work"] for r in success) if success else None,
                            median_source_work=median(r["source_work"] for r in sub),
                            median_planning_work=median(r["planning_work"] for r in sub),
                            median_frontier_work=median(r["frontier_work"] for r in sub),
                            median_witness_work=median(r["witness_work"] for r in sub)))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,fixtures=fixtures,oracle_fixture_checks=oracle_checks,
                full_projected_shared_repeated_independent_parity=verified,full_projected_minimal_plans=plans,
                synthetic_external_plan_revisions_supported=external,synthetic_fit_stale_refused=stale,
                equal_total_runs=len(rows),wrong_definitive=wrong,
                scope="Actual immutable pinned HKB, ordinary nonpairwise projected repair-state leaf source masks. All output evidence witness groups reconstructed in full, independent witness-free exact minimal repair frontier recomputed.",
                limits="Project only actual leaf groups outside admitted fit union, actual candidate head groups, caller exclusions; repair multiset/fit/revalidation unchanged. Scalar route projects current candidate only. Strict pairwise ineligible. Both projected and full controls receive same independent projected frontier verification, strict source base, plan witness and current pin. All cap/refusal denominators retained, no external writes or HKB/native authority.",summary=summary)
    Path(args.json).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items()if k!="summary"},indent=2))
    print(json.dumps([r for r in summary if r["heads"]=="ALL" and r["noise"]=="ALL" and r["kind"]=="ALL"],indent=2))


if __name__=="__main__":main()
