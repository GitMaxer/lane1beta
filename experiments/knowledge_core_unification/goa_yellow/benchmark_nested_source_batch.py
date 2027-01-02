"""Fresh same-call explicit source request batches vs repeated fused single calls."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .nested_source_fused import qualify_nested_sources_once
from .nested_source_batch import SourceExclusionRequest,qualify_nested_source_batch
from .nested_source_completeness import verify_source_diagnostic_tables_current
from .benchmark_nested_source_independence import fixture as general_fixture
from .benchmark_nested_source_fixed import fixture as fixed_fixture
from .test_nested_source_independence import oracle


def signed_groups(c,w,laws):
    # '+'/'-' labels are opaque source group identities, not signed HKB facts.
    names=sorted({f.source for f in w.facts}|{g for l in laws for g in l.sources})
    rename={g:f"{g}:{'+' if i%2 else '-'}" for i,g in enumerate(names)}
    new=c.Map(w.entities,w.roles,tuple(replace(f,source=rename[f.source]) for f in w.facts))
    ls=tuple(replace(l,sources=tuple(rename[g] for g in l.sources),
                     fit_versions=(("scope",new.scope_versions["scope"]),)) for l in laws)
    return new,ls


def requests_for(w,laws,q,strict):
    heads=tuple(dict.fromkeys(f.source for f in w.lookup("scope",q.subject,q.predicate)))
    body=tuple(dict.fromkeys(f.source for f in w.facts if f.role!=q.predicate))
    fit=tuple(dict.fromkeys(g for l in laws for g in l.sources))
    h0=heads[0] if heads else "absent:+"
    h1=heads[-1] if heads else "absent:-"
    b0=body[0] if body else "absent-body:+"
    f0=fit[0] if fit else "absent-fit:-"
    def ex(*gs):return tuple(dict.fromkeys(gs))
    # Different constraints, both pairwise modes when scheduled, and duplicate
    # zero-exclusion request at index8 to verify no result/source table cache.
    settings=[((),False),(ex(h0),False),(ex(b0),False),(ex(f0),False),
              (ex(h0,b0),False),((),strict),(("not-present:+",),False),
              (ex(h1),strict),((),False),(ex(h1,b0),False),(ex(f0,h0),False),
              (ex("not-present:-",b0),strict),(ex(h1),False),(ex(h0,h1),False),
              (ex(b0),strict),(ex(f0),strict)]
    return tuple(SourceExclusionRequest(f"request-{i}",gs,pair) for i,(gs,pair) in enumerate(settings))


def run(w,q,reqs,args,cap,mode):
    if mode=="batch":
        r=qualify_nested_source_batch(w,q,reqs,total_work_units=cap,**args)
        ds=[o.diagnostic for o in r.outcomes] if r.final_current_pin_verified else []
        outputs=tuple(ds)+tuple(None for _ in range(len(reqs)-len(ds)))
        return outputs,r.work_units,r.base_work,r.strict_base_reads
    # Strongest fixed fused per-request baseline; same ordered requests,
    # same full current qualification+independent table and witness replay.
    work=base=reads=0;outputs=[]
    for req in reqs:
        remaining=cap-work
        if req.max_work_units is not None:remaining=min(remaining,req.max_work_units)
        if remaining<=0:
            outputs.append(None);continue
        r=qualify_nested_sources_once(w,q,total_work_units=remaining,
                    caller_exclusions=req.caller_exclusions,pairwise_distinct_leaves=req.pairwise_distinct_leaves,
                    producer_mode=req.producer_mode,table_mode=req.table_mode,**args)
        work+=r.work_units;base+=r.base_work;reads+=r.strict_base_reads
        outputs.append(r.diagnostic if r.final_current_pin_verified else None)
    return tuple(outputs),work,base,reads


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--hkb-core",required=True);parser.add_argument("--json",required=True)
    parser.add_argument("--seeds",type=int,default=6);args=parser.parse_args()
    c=load_core(args.hkb_core);binding=bind_hkb_read(c.read)
    caps=(2048,4096,8192,16384,32768,65536,262144,1000000,10000000)
    modes=("repeated_fused","batch");sizes=(1,4,8,16)
    rows=[];fixtures=valid=conflicting=stale=wrong=fullparity=full_opportunities=0
    positive=negative=tamper=0
    for fixed in (False,True):
        strata=("variable_crossfit","many_alt","fixed_correlated","no_guard") if not fixed else (1,4,16,64,128)
        for i,stratum in enumerate(strata):
            for j in range(args.seeds):
                if fixed:
                    heads=stratum;kind=f"fixed-{heads}"
                    # Pairwise strict on all candidate counts, but reduce branch
                    # breadth on larger candidate fixtures to retain some costly
                    # strict successes within the common bounded producer.
                    branch=(1,2,4,8)[j%4] if heads<=16 else (1,2)[j%2]
                    w,laws,q=fixed_fixture(c,78500+100*heads+j,heads,branch)
                else:
                    heads=(1,4,8,16)[j%4];kind=stratum
                    w,laws,q=general_fixture(c,77300+100*i+j,kind,heads)
                w,laws=signed_groups(c,w,laws)
                pin,pinwork=caller_catalog_pin(binding,w,laws,owner="owner",context="scope")
                issued=issue_law_catalog(binding,w,laws,pin);assert issued.catalog
                kw=dict(binding=binding,catalog=issued.catalog,pin=pin,laws=laws)
                common=pinwork+issued.work_units
                reqs=requests_for(w,laws,q,strict=True)
                truths=[oracle(w,laws,q,r.caller_exclusions,r.pairwise_distinct_leaves) for r in reqs]
                fixtures+=1;valid+=1;last_full=None
                for n in sizes:
                    full={}
                    for cap in caps:
                        for mode in modes:
                            if common>cap:
                                rows.append(dict(fixed=fixed,kind=kind,heads=heads,n=n,cap=cap,mode=mode,expected="valid",
                                     accepted=0,all_complete=0,work=cap,base_work=0,base_reads=0,positive=0,negative=0));continue
                            outputs,work,bw,count=run(w,q,reqs[:n],kw,cap-common,mode)
                            assert len(outputs)==n and work+common<=cap
                            accepted=ps=ns=0
                            for d,t in zip(outputs,truths):
                                if d is not None:
                                    got={(x.object,x.head_group):x.status for x in d.candidates}
                                    assert got==t and not d.hkb_support_qualified and not d.execution_permitted
                                    accepted+=1;ps+=sum(x.status=="independent_conditional" for x in d.candidates)
                                    ns+=sum(x.status=="no_independent_derivation" for x in d.candidates)
                            rows.append(dict(fixed=fixed,kind=kind,heads=heads,n=n,cap=cap,mode=mode,expected="valid",
                                        accepted=accepted,all_complete=int(accepted==n),work=work+common,
                                        base_work=bw,base_reads=count,positive=ps,negative=ns))
                            if cap==10000000:full[mode]=outputs
                    a,b=full["repeated_fused"],full["batch"]
                    full_opportunities+=n
                    for x,y in zip(a,b):
                        if x is not None and y is not None:
                            fullparity+=1
                            assert {(c.object,c.head_group):c.status for c in x.candidates}=={(c.object,c.head_group):c.status for c in y.candidates}
                    if n==16:
                        last_full=b
                        for r in b:
                            if r:
                                positive+=sum(x.status=="independent_conditional" for x in r.candidates)
                                negative+=sum(x.status=="no_independent_derivation" for x in r.candidates)
                if last_full:
                    d=next((x for x in last_full if x is not None and x.candidates),None)
                    if d:
                        bad=replace(d,candidates=d.candidates[:-1])
                        v=verify_source_diagnostic_tables_current(w,q,bad,total_work_units=10000000,
                                    caller_exclusions=d.caller_exclusions,pairwise_distinct_leaves=d.pairwise_distinct_leaves,**kw)
                        assert not v.ok;tamper+=1
                # Fresh actual current conflict and stale Map/catalog snapshots.
                if j==0:
                    cw=w.revise(add=(c.Fact("new-conflict","scope",q.subject,q.predicate,"f","bad-head:+"),))
                    cl=tuple(replace(l,fit_versions=(("scope",cw.scope_versions["scope"]),)) for l in laws)
                    cp,cwork=caller_catalog_pin(binding,cw,cl,owner="owner",context="scope")
                    ci=issue_law_catalog(binding,cw,cl,cp);assert ci.catalog
                    ckw=dict(kw,catalog=ci.catalog,pin=cp,laws=cl)
                    sw=w.revise(add=(c.Fact("new-snapshot","scope",q.subject,"g","e","new-source:-"),))
                    for label,aw,ak,setup in (("conflict",cw,ckw,cwork+ci.work_units),("stale",sw,kw,common)):
                        fixtures+=1
                        if label=="conflict":conflicting+=1
                        else:stale+=1
                        n=8
                        for cap in caps:
                            for mode in modes:
                                if setup>cap:work=cap;bw=count=0
                                else:
                                    outputs,work,bw,count=run(aw,q,reqs[:n],ak,cap-setup,mode)
                                    assert all(x is None for x in outputs)
                                    work+=setup;assert work<=cap
                                rows.append(dict(fixed=fixed,kind=kind,heads=heads,n=n,cap=cap,mode=mode,expected=label,
                                           accepted=0,all_complete=0,work=work,base_work=bw,
                                           base_reads=count,positive=0,negative=0))
    summary=[]
    for fixed in (False,True,"ALL"):
        for expected in ("valid","conflict","stale","ALL"):
            for n in sizes:
                for cap in caps:
                    for mode in modes:
                        sub=[r for r in rows if r["cap"]==cap and r["mode"]==mode and r["n"]==n
                              and (fixed=="ALL" or r["fixed"]==fixed) and (expected=="ALL" or r["expected"]==expected)]
                        if not sub:continue
                        success=[r for r in sub if r["all_complete"]]
                        summary.append(dict(fixed=fixed,expected=expected,n=n,cap=cap,mode=mode,
                          attempts=len(sub),opportunities=len(sub)*n,accepted=sum(r["accepted"] for r in sub),
                          full_batches=len(success),positive=sum(r["positive"] for r in sub),
                          negative=sum(r["negative"] for r in sub),median_work=median(r["work"] for r in sub),
                          median_full_work=median(r["work"] for r in success) if success else None,
                          median_base_work=median(r["base_work"] for r in sub),
                          median_base_reads=median(r["base_reads"] for r in sub)))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,fixtures=fixtures,valid_fixtures=valid,
                actual_conflict_fixtures=conflicting,stale_catalog_fixtures=stale,
                equal_total_runs=len(rows),full_request_parity=fullparity,full_request_opportunities=full_opportunities,
                positive_head_diagnostics_16_request_batches=positive,
                negative_head_diagnostics_16_request_batches=negative,
                wrong_acceptances=wrong,tampered_batch_receipts_rejected=tamper,
                scope="Actual immutable pinned HKB, same typed query, explicit signed-looking opaque independence-group labels, different explicit exclusions/pairwise modes. No factual polarity inference.",
                limits="Whole pipeline charges common authorization/issue and exact same producer/table modes; repeated strongest fused one-call per request vs batch one strict base/materialization/final current check, independently rebuilds producer/source tables and witnesses for every request. No source result reuse, no cross-snapshot cache, no HKB/native support authority. All refusals retained.",summary=summary)
    Path(args.json).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items()if k!="summary"},indent=2))
    print(json.dumps([r for r in summary if r["expected"]=="valid" and r["fixed"]=="ALL"],indent=2))


if __name__=="__main__":main()
