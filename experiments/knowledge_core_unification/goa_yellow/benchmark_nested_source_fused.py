"""Fresh actual end-to-end single-base vs separate external source verification."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .nested_source_independence import qualify_nested_sources
from .nested_source_completeness import verify_source_diagnostic_tables_current
from .nested_source_fused import qualify_nested_sources_once
from .benchmark_nested_source_independence import fixture as general_fixture
from .benchmark_nested_source_fixed import fixture as fixed_fixture
from .test_nested_source_independence import oracle


def run(w,q,kw,cap,mode,producer,table):
    if mode=="fused":
        r=qualify_nested_sources_once(w,q,total_work_units=cap,producer_mode=producer,
                                     table_mode=table,**kw)
        return (r.diagnostic if r.complete_negative_diagnostics else None,r.base,r.work_units,
                r.base_work,r.producer_work,r.table_work,r.witness_work,r.final_work,r.strict_base_reads)
    a=qualify_nested_sources(w,q,total_work_units=cap,mode=producer,**kw)
    if not a.support_complete:
        return None,a.base,a.work_units,a.base_work,a.support_work,0,a.witness_work,0,1
    v=verify_source_diagnostic_tables_current(w,q,a,total_work_units=cap-a.work_units,mode=table,**kw)
    return (a if v.ok else None,a.base,a.work_units+v.work_units,a.base_work+v.base_work,
            a.support_work,v.table_work,a.witness_work+v.witness_work,0,2)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--hkb-core",required=True);parser.add_argument("--json",required=True)
    parser.add_argument("--seeds",type=int,default=10);args=parser.parse_args()
    c=load_core(args.hkb_core);binding=bind_hkb_read(c.read)
    caps=(2048,4096,8192,16384,32768,65536,262144,1000000,10000000)
    modes=("repeated","fused")
    rows=[];fixtures=valid=conflicts=stale=wrong=parity=positive=negative=tamper=0
    for fixed in (False,True):
        strata=("variable_crossfit","many_alt","fixed_correlated","no_guard") if not fixed else (1,4,16,64,128)
        for i,stratum in enumerate(strata):
            for j in range(args.seeds):
                if fixed:
                    heads=stratum;kind=f"fixed-{heads}"
                    w,laws,q=fixed_fixture(c,75200+100*heads+j,heads,(1,2,4,8)[j%4])
                    pair=False;ex=("head1",) if j%3==0 else ()
                else:
                    heads=(1,4,8,16)[j%4];kind=stratum
                    w,laws,q=general_fixture(c,76100+100*i+j,kind,heads)
                    pair=bool(j%2);ex=("head0",) if j%3==0 else ()
                p,pinwork=caller_catalog_pin(binding,w,laws,owner="owner",context="scope")
                issued=issue_law_catalog(binding,w,laws,p);assert issued.catalog
                kw=dict(binding=binding,catalog=issued.catalog,pin=p,laws=laws,caller_exclusions=ex,
                        pairwise_distinct_leaves=pair)
                producer="fixed_fit_masks" if fixed else "shared_masks"
                table="fixed_tables" if fixed else "general_tables" if pair else "projected_tables"
                common=pinwork+issued.work_units
                truth=oracle(w,laws,q,ex,pair);fixtures+=1;valid+=1;full={}
                for cap in caps:
                    for mode in modes:
                        if common>cap:
                            rows.append(dict(fixed=fixed,kind=kind,heads=heads,cap=cap,mode=mode,expected="valid",
                                 accepted=0,work=cap,base_work=0,producer_work=0,table_work=0,
                                 witness_work=0,final_work=0,base_reads=0,positive=0,negative=0));continue
                        r,base,work,bw,pw,tw,vw,fw,count=run(w,q,kw,cap-common,mode,producer,table)
                        total=common+work;assert total<=cap
                        good=0;ps=ns=0
                        if r is not None:
                            got={(x.object,x.head_group):x.status for x in r.candidates}
                            assert got==truth and not r.hkb_support_qualified and not r.execution_permitted
                            good=1;ps=sum(x.status=="independent_conditional" for x in r.candidates)
                            ns=sum(x.status=="no_independent_derivation" for x in r.candidates)
                        rows.append(dict(fixed=fixed,kind=kind,heads=heads,cap=cap,mode=mode,expected="valid",
                                  accepted=good,work=total,base_work=bw,producer_work=pw,table_work=tw,
                                  witness_work=vw,final_work=fw,base_reads=count,positive=ps,negative=ns))
                        if cap==10000000:full[mode]=r
                if full["fused"] is not None and full["repeated"] is not None:
                    parity+=1;r=full["fused"]
                    positive+=sum(x.status=="independent_conditional" for x in r.candidates)
                    negative+=sum(x.status=="no_independent_derivation" for x in r.candidates)
                    # Public external verifier must still reject a tampered
                    # fused receipt using a fresh strict current base.
                    bad=replace(r,candidates=tuple(replace(x,status="no_independent_derivation",root_node=None,
                           leaf_groups=(),selected_fit_groups=()) if x.root_node is not None else x for x in r.candidates),nodes=())
                    if bad.candidates==r.candidates:bad=replace(r,candidates=r.candidates[:-1])
                    v=verify_source_diagnostic_tables_current(w,q,bad,total_work_units=10000000,mode=table,**kw)
                    assert not v.ok;tamper+=1
                # Additional actual newly conflicting and stale current Maps,
                # using exactly one fresh adversarial fixture per stratum.
                if j==0:
                    cw=w.revise(add=(c.Fact("new-conflict","scope",q.subject,q.predicate,"f","bad-head"),))
                    cl=tuple(replace(l,fit_versions=(("scope",cw.scope_versions["scope"]),)) for l in laws)
                    cp,cwork=caller_catalog_pin(binding,cw,cl,owner="owner",context="scope")
                    ci=issue_law_catalog(binding,cw,cl,cp);assert ci.catalog
                    ckw=dict(kw,catalog=ci.catalog,pin=cp,laws=cl)
                    sw=w.revise(add=(c.Fact("stale-new","scope",q.subject,"g","e","new-source"),))
                    for label,aw,ak,setup in (("conflict",cw,ckw,cwork+ci.work_units),
                                               ("stale",sw,kw,common)):
                        fixtures+=1
                        if label=="conflict":conflicts+=1
                        else:stale+=1
                        for cap in caps:
                            for mode in modes:
                                if setup>cap:
                                    row=dict(accepted=0,work=cap,base_work=0,producer_work=0,table_work=0,
                                             witness_work=0,final_work=0,base_reads=0,positive=0,negative=0)
                                else:
                                    diagnostic,base,work,bw,pw,tw,vw,fw,count=run(aw,q,ak,cap-setup,mode,producer,table)
                                    assert diagnostic is None
                                    assert setup+work<=cap
                                    row=dict(accepted=0,work=setup+work,base_work=bw,producer_work=pw,
                                             table_work=tw,witness_work=vw,final_work=fw,base_reads=count,
                                             positive=0,negative=0)
                                rows.append(dict(fixed=fixed,kind=kind,heads=heads,cap=cap,mode=mode,expected=label,**row))
    summary=[]
    for fixed in (False,True,"ALL"):
        for expected in ("valid","conflict","stale","ALL"):
            for heads in (1,4,8,16,64,128,"ALL"):
                for cap in caps:
                    for mode in modes:
                        sub=[r for r in rows if r["cap"]==cap and r["mode"]==mode and
                             (fixed=="ALL" or r["fixed"]==fixed) and (expected=="ALL" or r["expected"]==expected)
                             and (heads=="ALL" or r["heads"]==heads)]
                        if not sub:continue
                        success=[r for r in sub if r["accepted"]]
                        summary.append(dict(fixed=fixed,expected=expected,heads=heads,cap=cap,mode=mode,
                             attempts=len(sub),accepted=len(success),positive=sum(r["positive"] for r in sub),
                             negative=sum(r["negative"] for r in sub),median_work=median(r["work"] for r in sub),
                             median_accepted_work=median(r["work"] for r in success) if success else None,
                             median_base_work=median(r["base_work"] for r in sub),
                             median_producer_work=median(r["producer_work"] for r in sub),
                             median_table_work=median(r["table_work"] for r in sub),
                             median_witness_work=median(r["witness_work"] for r in sub),
                             median_final_work=median(r["final_work"] for r in sub),
                             median_base_reads=median(r["base_reads"] for r in sub)))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,fixtures=fixtures,valid_fixtures=valid,actual_conflict_fixtures=conflicts,
                stale_catalog_fixtures=stale,full_valid_parity=parity,positive_head_diagnostics=positive,
                negative_head_diagnostics=negative,tampered_fused_receipts_rejected=tamper,
                equal_total_runs=len(rows),wrong_acceptances=wrong,
                scope="Actual immutable pinned HKB, internally generated same-call strict base, producer masks plus independent closed tables and actual current witness. No external base/result/lease parameter.",
                limits="Whole pipeline includes common caller authorization+issue, exact same producer/table modes. Repeated public verifier freshly recomputes strict current base and checks external source witnesses; fused shares only internal immutable same-call strict base/laws, independently recomputes complete table and replays positive witnesses once, charged reserved final precise pin check. No HKB/native support authority.",
                summary=summary)
    Path(args.json).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items()if k!="summary"},indent=2))
    print(json.dumps([r for r in summary if r["heads"]=="ALL" and r["expected"]=="valid"],indent=2))


if __name__=="__main__":main()
