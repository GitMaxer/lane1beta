"""Fresh variable-fit source-heavy exact endpoint quotient vs full tables."""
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
from .nested_source_independence import qualify_nested_sources,IndependenceBudget
from .nested_source_completeness import verify_source_diagnostic_tables_current
from .test_nested_source_independence import oracle

B=IndependenceBudget(max_groups=512,max_states_per_bucket=4096,max_states=65536,
                     max_nodes=65536,max_witness_nodes=65536,max_head_groups=256)


def fixture(c,seed,nheads,noise,kind):
    rng=random.Random(seed)
    roles=tuple(c.Role(x,"N","N",True) for x in ("h","m","t","r","s","u","g","v"))
    entities={x:"N" for x in "abcdefg"}
    headgroups=tuple(f"head{i}" if i else "fit-o" for i in range(nheads))
    facts=[]
    def f(key,x,p,y,g):facts.append(c.Fact(key,"scope",x,p,y,g))
    for j,g in enumerate(headgroups):f("head-"+str(j),"a","h","d",g)
    f("head-dup","a","h","d",headgroups[-1])
    fit=("fit-o","fit-i","fit-t","fit-alt")
    for p,x,y in (("r","a","b"),("s","b","c"),("u","c","d"),("g","a","e"),("v","a","c")):
        if kind=="negative" and p in ("s","v"):
            # Every possible m proof uses sibling's fit group: actual
            # conditional paths exist but no compatible global source proof.
            groups=("fit-t",)
        else:
            pool=headgroups+fit
            groups=tuple(rng.sample(pool,2))
            if kind!="relevant_only":
                groups+=tuple(f"irrelevant-{seed}-{p}-{j}" for j in range(noise))
            else:
                groups+=tuple(rng.choice(pool) for j in range(noise))
        for j,g in enumerate(groups):f(f"{p}-{j}",x,p,y,g)
    w=c.Map(entities,roles,tuple(facts));pins=(("scope",w.scope_versions["scope"]),)
    laws=(c.Law("outer",("m","t"),"h",sources=("fit-o",),fit_versions=pins),
          c.Law("inner",("r","s"),"m",("g","e"),("fit-i",),pins),
          c.Law("alt",("v",),"m",("g","e"),("fit-alt",),pins),
          c.Law("sibling",("u",),"t",sources=("fit-t",),fit_versions=pins))
    return w,laws,Query("a","h")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--hkb-core",required=True);parser.add_argument("--json",required=True)
    parser.add_argument("--seeds",type=int,default=8);args=parser.parse_args()
    c=load_core(args.hkb_core);binding=bind_hkb_read(c.read)
    caps=(4096,8192,16384,32768,65536,262144,1000000,10000000)
    modes=("general_tables","projected_tables","scalar_tables","projected_scalar_tables")
    rows=[];fixtures=receipts=refusals=positive=negative=wrong=tamper=0
    for heads in (4,16,64):
        for noise in (0,2,4):
            for j in range(args.seeds):
                kind=("mixed","negative","relevant_only")[j%3]
                w,laws,q=fixture(c,74000+heads*100+noise*10+j,heads,noise,kind)
                ex=("head1",) if j%2==0 else ()
                pin=caller_catalog_pin(binding,w,laws,owner="owner",context="scope")[0]
                cat=issue_law_catalog(binding,w,laws,pin).catalog
                kw=dict(binding=binding,catalog=cat,pin=pin,laws=laws,caller_exclusions=ex,
                        independence_budget=B,pairwise_distinct_leaves=False)
                r=qualify_nested_sources(w,q,total_work_units=10000000,mode="shared_masks",**kw)
                fixtures+=1
                if not r.support_complete:
                    refusals+=1
                    for cap in caps:
                        for mode in modes:
                            rows.append(dict(heads=heads,noise=noise,kind=kind,cap=cap,mode=mode,receipt=0,
                                             accepted=0,work=0,table_work=0,states=0))
                    continue
                receipts+=1
                truth=oracle(w,laws,q,ex,False)
                assert {(v.object,v.head_group):v.status for v in r.candidates}==truth
                positive+=sum(v.status=="independent_conditional" for v in r.candidates)
                negative+=sum(v.status=="no_independent_derivation" for v in r.candidates)
                for cap in caps:
                    for mode in modes:
                        v=verify_source_diagnostic_tables_current(w,q,r,total_work_units=cap,mode=mode,**kw)
                        assert v.work_units<=cap and not v.hkb_support_qualified and not v.execution_permitted
                        rows.append(dict(heads=heads,noise=noise,kind=kind,cap=cap,mode=mode,receipt=1,
                            accepted=int(v.ok),work=v.work_units,table_work=v.table_work,states=v.table_updates))
                bad=replace(r,candidates=r.candidates[:-1])
                v=verify_source_diagnostic_tables_current(w,q,bad,total_work_units=10000000,mode="projected_tables",**kw)
                assert not v.ok;tamper+=1
    summary=[]
    for heads in (4,16,64,"ALL"):
        for noise in (0,2,4,"ALL"):
            for kind in ("mixed","negative","relevant_only","ALL"):
                for cap in caps:
                    for mode in modes:
                        sub=[r for r in rows if r["cap"]==cap and r["mode"]==mode and
                             (heads=="ALL" or r["heads"]==heads) and (noise=="ALL" or r["noise"]==noise)
                             and (kind=="ALL" or r["kind"]==kind)]
                        if not sub:continue
                        success=[r for r in sub if r["accepted"]]
                        summary.append(dict(heads=heads,noise=noise,kind=kind,cap=cap,mode=mode,
                                  attempts=len(sub),receipts=sum(r["receipt"] for r in sub),accepted=len(success),
                                  median_work=median(r["work"] for r in sub),
                                  median_table_work=median(r["table_work"] for r in sub),
                                  median_states=median(r["states"] for r in sub),
                                  median_accepted_work=median(r["work"] for r in success) if success else None))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,fixtures=fixtures,producer_receipts=receipts,
                producer_refusals=refusals,oracle_receipts=receipts,positive_head_diagnostics=positive,
                negative_head_diagnostics=negative,equal_total_runs=len(rows),wrong_acceptances=wrong,
                tampered_omissions_rejected=tamper,
                scope="Fresh actual variable-fit nested HKB, ordinary nonpairwise exact leaf mask projection. Independent current proof+external witness verification unchanged.",
                limits="Project only leaf group identities outside union(selected law fit groups), actual candidate head groups, caller exclusions. Scalar projection may omit other head groups because only its current candidate matters. Strict pairwise ineligible. Prior valid producer receipts independently oracle-checked. Acceptance-only given existing receipt, producer refusals retained, no automatic HKB/native support authority.",
                summary=summary)
    Path(args.json).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items()if k!="summary"},indent=2))
    print(json.dumps([r for r in summary if r["heads"]=="ALL" and r["noise"]=="ALL" and r["kind"]=="ALL"],indent=2))


if __name__=="__main__":main()
