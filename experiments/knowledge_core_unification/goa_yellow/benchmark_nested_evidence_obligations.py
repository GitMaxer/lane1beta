"""Fresh actual HKB nested evidence frontier, exhaustive oracle and revisions."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
from statistics import median

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .proofs import Query
from .nested_source_fused import qualify_nested_sources_once
from .nested_evidence_obligations import plan_nested_evidence
from .test_nested_evidence_obligations import oracle_plans,normalized


def fixture(c,seed,kind,nheads,stable):
    rng=random.Random(seed)
    roles=tuple(c.Role(p,"N","N",True) for p in ("h","m","t","r","s","u","g","v"))
    entities={x:"N" for x in "abcdefg"}
    facts=[]
    def f(key,x,p,y,g,scope="scope"):facts.append(c.Fact(key,scope,x,p,y,g))
    if kind not in ("unknown","unobserved_conditional"):
        for i in range(nheads):f("head-"+str(i),"a","h","d","fit-o" if i==0 else f"head{i}")
        if nheads:f("head-duplicate","a","h","d","fit-o")
    groups=("fit-o","fit-i","fit-t","fit-alt","src-a","src-b")+tuple(f"head{i}" for i in range(1,nheads))
    for p,x,y in (("r","a","b"),("s","b","c"),("u","c","d"),("g","a","e"),("v","a","c")):
        if kind in ("unknown","observed_only") and p in ("s","v"):continue
        if kind=="blocked_sibling" and p in ("s","v"):gs=("fit-t",)
        elif kind=="guard_blocked" and p=="g":gs=("fit-i","fit-alt")
        elif kind=="branch_alternatives" and p in ("s","v"):gs=("fit-t",)
        else:gs=tuple(rng.sample(groups,min(len(groups),1+jitter(seed,p))))
        for j,g in enumerate(gs):f(f"{p}-{j}",x,p,y,g)
    if kind=="actual_conflict":f("head-conflict","a","h","f","conflicting-head")
    if stable:f("fit-observation","a","r","b","fitted-training","fit")
    w=c.Map(entities,roles,tuple(facts));scope="fit" if stable else "scope"
    pins=((scope,w.scope_versions[scope]),)
    laws=(c.Law("outer",("m","t"),"h",sources=("fit-o",),fit_versions=pins),
          c.Law("inner",("r","s"),"m",("g","e"),("fit-i",),pins),
          c.Law("sibling",("u",),"t",sources=("fit-t",),fit_versions=pins),
          c.Law("alt",("v",),"m",("g","e"),("fit-alt",),pins))
    return w,laws,Query("a","h")


def jitter(seed,p):return (seed+ord(p))%2


def args_for(binding,w,laws):
    pin,pinwork=caller_catalog_pin(binding,w,laws,owner="owner",context="scope")
    issue=issue_law_catalog(binding,w,laws,pin);assert issue.catalog
    return dict(binding=binding,catalog=issue.catalog,pin=pin,laws=laws),pinwork+issue.work_units


def verify_external_plan(c,binding,w,laws,q,route,plan,exclude,pairwise,seed,omit=False):
    """Actual test-only externally supplied fresh HKB observations and revision."""
    facts=[];head_source=None;j=0;skipped=False
    for req in plan.requirements:
        for i in range(req.observation_count):
            if omit and not skipped and req.kind=="independently_reobserve_premise":
                skipped=True;continue
            g=f"externally-verified-{seed}-{j}"
            assert g not in plan.fresh_groups_distinct_from and g not in {f.source for f in w.facts}
            prop=req.proposition
            facts.append(c.Fact(f"external-{seed}-{j}","scope",prop.subject,prop.predicate,prop.object,g))
            if req.kind!="independently_reobserve_premise":head_source=g
            j+=1
    if omit and not skipped:return None
    new=w.revise(add=tuple(facts));kw,_=args_for(binding,new,laws)
    r=qualify_nested_sources_once(new,q,total_work_units=1000000,caller_exclusions=exclude,
                                 pairwise_distinct_leaves=pairwise,**kw)
    if plan.requires_fit_revalidation:
        assert not r.complete_negative_diagnostics
        return "stale_refused"
    assert r.complete_negative_diagnostics,r.reason
    candidate=route.head_group if route.mode=="existing_head_group" else head_source
    actual={(x.object,x.head_group):x.status for x in r.diagnostic.candidates}
    supported=actual.get((route.object,candidate))=="independent_conditional"
    assert supported!=omit,(route,pairwise,omit,actual)
    return "minimal_omission_refused" if omit else "externally_supported"


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--hkb-core",required=True);parser.add_argument("--json",required=True)
    parser.add_argument("--seeds",type=int,default=10);args=parser.parse_args()
    c=load_core(args.hkb_core);binding=bind_hkb_read(c.read)
    caps=(2048,4096,8192,16384,32768,65536,262144,1000000,10000000)
    modes=("shared_frontier","repeated_frontier")
    rows=[];fixtures=oracle_count=parity=unknown_count=conflict_count=stale_count=0
    external=external_stale=omissions=plans=wrong=0
    kinds=("blocked_sibling","branch_alternatives","guard_blocked","observed_only","unobserved_conditional","unknown","actual_conflict")
    for i,kind in enumerate(kinds):
        for j in range(args.seeds):
            seed=82000+100*i+j;heads=(1,4,8)[j%3];stable=bool(j%2==0)
            w,laws,q=fixture(c,seed,kind,heads,stable)
            pair=bool(j%3==0);exclude=("head1",) if j%4==0 else ()
            kw,common=args_for(binding,w,laws);fixtures+=1
            if kind=="actual_conflict":
                truth=None;conflict_count+=1
            else:
                truth=oracle_plans(w,laws,q,exclude,pair);oracle_count+=1
                if kind=="unknown":unknown_count+=1
            full={}
            for cap in caps:
                for mode in modes:
                    if common>cap:
                        rows.append(dict(kind=kind,heads=heads,pairwise=pair,cap=cap,mode=mode,complete=0,
                             conflict=0,stale=0,work=cap,source_work=0,planning_work=0,witness_work=0,plans=0));continue
                    r=plan_nested_evidence(w,q,total_work_units=cap-common,mode=mode,
                                 caller_exclusions=exclude,pairwise_distinct_leaves=pair,**kw)
                    assert r.work_units+common<=cap and not r.execution_permitted and not r.write_permitted and not r.hkb_support_qualified
                    complete=conflict=0;nplans=0
                    if r.complete_frontier:
                        if kind=="unknown":
                            assert r.status=="unknown_questions_only" and not r.routes and all(q.object is None for q in r.questions)
                            local=r.source.base.read.nested
                            assert {(x.subject,x.predicate) for x in r.questions}=={(s.subject,s.predicate) for s in local.view.slots if s.status=="missing"}
                        else:
                            assert truth is not None and normalized(r)==truth,(kind,j,normalized(r),truth)
                        complete=1;nplans=sum(len(x.alternatives) for x in r.routes)
                    elif kind=="actual_conflict" and r.status=="conflict":conflict=1
                    rows.append(dict(kind=kind,heads=heads,pairwise=pair,cap=cap,mode=mode,complete=complete,
                              conflict=conflict,stale=0,work=r.work_units+common,source_work=r.source_work,
                              planning_work=r.planning_work,witness_work=r.witness_work,plans=nplans))
                    if cap==10000000:full[mode]=r
            if full["shared_frontier"].complete_frontier and full["repeated_frontier"].complete_frontier:
                a=full["shared_frontier"];b=full["repeated_frontier"]
                assert normalized(a)==normalized(b);parity+=1
                plans+=sum(len(x.alternatives) for x in a.routes)
                # Synthetic separately supplied actual external evidence for
                # one existing and one fresh-head minimal plan where available.
                for target in ("existing_head_group","new_head_observation"):
                    route=next((x for x in a.routes if x.mode==target and x.alternatives),None)
                    if route:
                        p=route.alternatives[0]
                        v=verify_external_plan(c,binding,w,laws,q,route,p,exclude,pair,seed)
                        if v=="externally_supported":
                            external+=1
                            v=verify_external_plan(c,binding,w,laws,q,route,p,exclude,pair,seed,omit=True)
                            if v=="minimal_omission_refused":omissions+=1
                        elif v=="stale_refused":external_stale+=1
            # One actually revised stale catalog per stratum, no invented repair.
            if j==0:
                revised=w.revise(add=(c.Fact("revision","other","a","r","b","new-other"),))
                stale_count+=1
                for mode in modes:
                    r=plan_nested_evidence(revised,q,total_work_units=1000000,mode=mode,
                            caller_exclusions=exclude,pairwise_distinct_leaves=pair,**kw)
                    assert not r.complete_frontier and not r.routes and not r.questions
                    rows.append(dict(kind="stale",heads=heads,pairwise=pair,cap=1000000,mode=mode,
                              complete=0,conflict=0,stale=int(r.status=="stale"),
                              work=r.work_units+common,source_work=r.source_work,planning_work=r.planning_work,
                              witness_work=r.witness_work,plans=0))
    summary=[]
    for kind in (*kinds,"stale","ALL"):
        for heads in (1,4,8,"ALL"):
            for cap in caps:
                for mode in modes:
                    sub=[r for r in rows if r["cap"]==cap and r["mode"]==mode and
                         (kind=="ALL" or r["kind"]==kind) and (heads=="ALL" or r["heads"]==heads)]
                    if not sub:continue
                    summary.append(dict(kind=kind,heads=heads,cap=cap,mode=mode,attempts=len(sub),
                         complete=sum(r["complete"] for r in sub),conflict=sum(r["conflict"] for r in sub),stale=sum(r["stale"] for r in sub),
                         plans=sum(r["plans"] for r in sub),median_work=median(r["work"] for r in sub),
                         median_source_work=median(r["source_work"] for r in sub),
                         median_planning_work=median(r["planning_work"] for r in sub),
                         median_witness_work=median(r["witness_work"] for r in sub)))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,fixtures=fixtures,actual_conflict_fixtures=conflict_count,
                unknown_fixtures=unknown_count,stale_revision_fixtures=stale_count,
                independent_exhaustive_oracle_fixtures=oracle_count,full_shared_repeated_parity=parity,
                equal_total_runs=len(rows),wrong_definitive=wrong,full_minimal_plans=plans,
                synthetic_external_plan_revisions_supported=external,
                synthetic_external_plan_revisions_stale_refused=external_stale,
                synthetic_minimal_omission_refused=omissions,
                scope="Actual immutable pinned HKB, nested source diagnostics and exact same-observed-proposition external evidence obligations. Independent exhaustive proof-tree oracle. External revision observations in synthetic benchmark only.",
                limits="Per-route all inclusion-minimal repair multisets under declared acyclic Laws, current observed shapes, global fit/guard/sibling source compatibility and optional pairwise multiplicity. Shared frontier vs strongest memoized repeated per-head frontier, total cost includes common caller authorization+issue+strict source diagnostics+planner/independent plan witness. Unknown only typed missing-slot questions, conflict/stale no plans, no future source names or writes. Fit revalidation includes every reachable selected competitor, not just chosen proof.",
                summary=summary)
    Path(args.json).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items()if k!="summary"},indent=2))
    print(json.dumps([r for r in summary if r["kind"]=="ALL" and r["heads"]=="ALL"],indent=2))


if __name__=="__main__":main()
