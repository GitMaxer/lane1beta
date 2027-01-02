"""Fresh actual HKB external source diagnostic completeness comparisons."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .nested_source_independence import qualify_nested_sources,verify_source_diagnostic_current
from .nested_source_completeness import verify_source_diagnostic_tables_current
from .benchmark_nested_source_independence import fixture as general_fixture
from .benchmark_nested_source_fixed import fixture as fixed_fixture
from .test_nested_source_independence import oracle


def verify(mode,w,q,r,args,cap,fixed):
    if mode=="full_scalar_replay":
        return verify_source_diagnostic_current(w,q,r,total_work_units=cap,
                           scalar_mode="fixed_scalar" if fixed else "scalar",**args)
    if mode=="independent_tables":
        return verify_source_diagnostic_tables_current(w,q,r,total_work_units=cap,
                           mode="fixed_tables" if fixed else "general_tables",**args)
    return verify_source_diagnostic_tables_current(w,q,r,total_work_units=cap,
                           mode="fixed_scalar_tables" if fixed else "scalar_tables",**args)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--hkb-core",required=True);parser.add_argument("--json",required=True)
    parser.add_argument("--seeds",type=int,default=10);args=parser.parse_args()
    c=load_core(args.hkb_core);binding=bind_hkb_read(c.read)
    caps=(1024,2048,4096,8192,16384,32768,65536,262144,1000000,10000000)
    modes=("full_scalar_replay","scalar_tables","independent_tables")
    rows=[];fixtures=0;producer_ok=0;producer_refused=0;oracle_checks=0;negatives=0;positives=0
    tamper_attempts=tamper_rejected=tamper_budget=0;conflicts=0;conflict_rejected=0
    full_verified=0
    for fixed in (False,True):
        strata=("variable_crossfit","many_alt","fixed_correlated","no_guard") if not fixed else (1,4,16,64,128)
        for i,stratum in enumerate(strata):
            for j in range(args.seeds):
                if fixed:
                    heads=stratum;kind=f"fixed-{heads}"
                    w,laws,q=fixed_fixture(c,72300+100*heads+j,heads,(1,2,4,8)[j%4])
                    pair=False;ex=("head1",) if j%3==0 else ()
                else:
                    heads=(1,4,8,16)[j%4];kind=stratum
                    w,laws,q=general_fixture(c,71100+100*i+j,kind,heads)
                    pair=bool(j%2);ex=("head0",) if j%3==0 else ()
                pin,pinwork=caller_catalog_pin(binding,w,laws,owner="owner",context="scope")
                issued=issue_law_catalog(binding,w,laws,pin);assert issued.catalog
                kw=dict(binding=binding,catalog=issued.catalog,pin=pin,laws=laws,caller_exclusions=ex,
                        pairwise_distinct_leaves=pair)
                r=qualify_nested_sources(w,q,total_work_units=10000000,
                         mode="fixed_fit_masks" if fixed else "shared_masks",**kw)
                fixtures+=1
                if not r.support_complete:
                    producer_refused+=1
                    # All receipt acceptance arms retain producer refusal.
                    for cap in caps:
                        for mode in modes:
                            for basis in ("acceptance","whole_pipeline"):
                                rows.append(dict(fixed=fixed,kind=kind,heads=heads,pair=pair,cap=cap,mode=mode,basis=basis,
                                    accepted=0,work=0,table_work=0,witness_work=0,base_work=0,producer=0))
                    continue
                producer_ok+=1
                truth=oracle(w,laws,q,ex,pair)
                assert {(v.object,v.head_group):v.status for v in r.candidates}==truth
                oracle_checks+=1
                negatives+=sum(c.status=="no_independent_derivation" for c in r.candidates)
                positives+=sum(c.status=="independent_conditional" for c in r.candidates)
                common=pinwork+issued.work_units+r.work_units
                maxresults={}
                for cap in caps:
                    for mode in modes:
                        for basis in ("acceptance","whole_pipeline"):
                            setup=0 if basis=="acceptance" else common
                            if setup>cap:
                                rows.append(dict(fixed=fixed,kind=kind,heads=heads,pair=pair,cap=cap,mode=mode,basis=basis,
                                    accepted=0,work=cap,table_work=0,witness_work=0,base_work=0,producer=common));continue
                            v=verify(mode,w,q,r,kw,cap-setup,fixed)
                            work=setup+v.work_units
                            assert work<=cap
                            if hasattr(v,"hkb_support_qualified"):assert not v.hkb_support_qualified and not v.execution_permitted
                            rows.append(dict(fixed=fixed,kind=kind,heads=heads,pair=pair,cap=cap,mode=mode,basis=basis,
                                accepted=int(v.ok),work=work,table_work=getattr(v,"table_work",0),
                                witness_work=getattr(v,"witness_work",0),base_work=getattr(v,"base_work",0),producer=common))
                            if cap==10000000 and basis=="acceptance":maxresults[mode]=v
                full_verified+=sum(v.ok for v in maxresults.values())
                # Independently forged negative inventory with every positive
                # node removed. If all negative, forge a false positive instead.
                if any(c.root_node is not None for c in r.candidates):
                    badcs=tuple(replace(c,status="no_independent_derivation",root_node=None,
                          leaf_groups=(),selected_fit_groups=()) if c.root_node is not None else c for c in r.candidates)
                    bad=replace(r,candidates=badcs,nodes=())
                else:
                    ix=next((k for k,c in enumerate(r.candidates) if c.status=="no_independent_derivation"),None)
                    if ix is None:bad=replace(r,candidates=r.candidates[:-1])
                    else:
                        badcs=list(r.candidates);badcs[ix]=replace(badcs[ix],status="independent_conditional",root_node=0)
                        bad=replace(r,candidates=tuple(badcs))
                for tampered in (bad,replace(r,candidates=r.candidates[:-1])):
                    for mode in modes:
                        tamper_attempts+=1;v=verify(mode,w,q,tampered,kw,10000000,fixed)
                        assert not v.ok
                        if "limit" in v.reason or "budget" in v.reason or "deferred" in v.reason:
                            tamper_budget+=1
                        else:tamper_rejected+=1
                # Live conflict cannot be masked even by actual prior receipt.
                if j==0:
                    conflict_w=w.revise(add=(c.Fact("external-conflict","scope",q.subject,q.predicate,"f","bad-head"),))
                    conflict_laws=tuple(replace(l,fit_versions=(("scope",conflict_w.scope_versions["scope"]),)) for l in laws)
                    p2=caller_catalog_pin(binding,conflict_w,conflict_laws,owner="owner",context="scope")[0]
                    cat2=issue_law_catalog(binding,conflict_w,conflict_laws,p2).catalog
                    kw2=dict(binding=binding,catalog=cat2,pin=p2,laws=conflict_laws,caller_exclusions=ex,pairwise_distinct_leaves=pair)
                    conflicts+=1
                    v=verify("independent_tables",conflict_w,q,r,kw2,10000000,fixed)
                    assert not v.ok and v.reason.startswith("unfiltered_base:")
                    conflict_rejected+=1
    summary=[]
    for fixed in (False,True,"ALL"):
        for heads in (1,4,8,16,64,128,"ALL"):
            for basis in ("acceptance","whole_pipeline"):
                for cap in caps:
                    for mode in modes:
                        sub=[r for r in rows if r["basis"]==basis and r["cap"]==cap and r["mode"]==mode
                             and (fixed=="ALL" or r["fixed"]==fixed) and (heads=="ALL" or r["heads"]==heads)]
                        if not sub:continue
                        success=[r for r in sub if r["accepted"]]
                        summary.append(dict(fixed=fixed,heads=heads,basis=basis,cap=cap,mode=mode,attempts=len(sub),
                            accepted=len(success),median_work=median(r["work"] for r in sub),
                            median_accepted_work=median(r["work"] for r in success) if success else None,
                            median_table_work=median(r["table_work"] for r in sub),
                            median_base_work=median(r["base_work"] for r in sub),
                            median_witness_work=median(r["witness_work"] for r in sub)))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,fixtures=fixtures,producer_receipts=producer_ok,
                producer_refusals=producer_refused,exhaustive_oracle_receipts=oracle_checks,
                positive_head_diagnostics=positives,negative_head_diagnostics=negatives,
                equal_total_runs=len(rows),full_verified_acceptances=full_verified,wrong_acceptances=0,
                tamper_attempts=tamper_attempts,tamper_rejected=tamper_rejected,tamper_budget_refusals=tamper_budget,
                current_conflict_rejected=conflict_rejected,current_conflict_attempts=conflicts,
                scope="Actual immutable pinned HKB, full current unfiltered catalog base and actual positive witness replay; independent complete endpoint exclusion tables check all supplied negative statuses.",
                limits="Compared prior full per-source scalar replay (fixed strongest when eligible), independent scalar tables no witness generation, independent shared tables. Acceptance-only given prior receipt, whole-pipeline also precharges common caller authorization+issue+producer proof. No producer masks/digest relied upon, no HKB/native support authority. All refusals retained.",summary=summary)
    Path(args.json).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="summary"},indent=2))
    print(json.dumps([r for r in summary if r["heads"]=="ALL"],indent=2))


if __name__=="__main__":main()
