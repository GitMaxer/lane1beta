"""Fixed common-fit nested source bitsets vs strongest repeated scalar."""
import argparse
import json
from pathlib import Path
import random
from statistics import median

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .proofs import Query
from .nested_source_independence import qualify_nested_sources
from .test_nested_source_independence import oracle


def fixture(c,seed,nheads,branching,conflict=False):
    rng=random.Random(seed)
    roles=tuple(c.Role(x,"N","N",x!="r") for x in ("h","m","t","r","s","u","g","v"))
    entities={x:"N" for x in "acdefg"};bs=tuple(f"b{i}" for i in range(branching))
    entities.update({x:"N" for x in bs});facts=[]
    def f(key,x,p,y,g):facts.append(c.Fact(key,"scope",x,p,y,g))
    headgroups=tuple(f"head{i}" if i else "fit" for i in range(nheads))
    for j,g in enumerate(headgroups):f("head-"+str(j),"a","h","d",g)
    f("head-dup","a","h","d",headgroups[-1])
    pool=headgroups+("fit-correlated","body1","body2","body3")
    choices=2 if branching<=2 else 4
    def add_group(key,x,p,y):
        groups=tuple(rng.sample(pool,min(choices,len(pool))))
        for j,g in enumerate(groups):f(f"{key}-{j}",x,p,y,g)
    for i,b in enumerate(bs):
        add_group("r"+str(i),"a","r",b);add_group("s"+str(i),b,"s","c")
    add_group("v","a","v","c");add_group("u","c","u","d");add_group("g","a","g","e")
    if conflict:f("conflict","a","h","f","conflicting-head")
    w=c.Map(entities,roles,tuple(facts));pins=(("scope",w.scope_versions["scope"]),)
    fit=("fit","fit-correlated")
    laws=(c.Law("outer",("m","t"),"h",sources=fit,fit_versions=pins),
          c.Law("inner",("r","s"),"m",("g","e"),fit,pins),
          c.Law("alt",("v",),"m",("g","e"),tuple(reversed(fit)),pins),
          c.Law("sibling",("u",),"t",sources=fit,fit_versions=pins))
    return w,laws,Query("a","h")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--hkb-core",required=True);parser.add_argument("--json",required=True)
    parser.add_argument("--seeds",type=int,default=10);args=parser.parse_args()
    c=load_core(args.hkb_core);binding=bind_hkb_read(c.read)
    caps=(2048,4096,8192,16384,32768,65536,262144,1000000,10000000)
    modes=("fixed_fit_masks","fixed_scalar","shared_masks")
    rows=[];oracle_checks=0;fixtures=0;conflict_fixtures=0;parity=0
    for nheads in (1,4,16,64,128):
        for j in range(args.seeds):
            branching=(1,2,4,8)[j%4]
            conflict=(j==args.seeds-1 and nheads>1)
            w,laws,q=fixture(c,70000+100*nheads+j,nheads,branching,conflict)
            ex=("conflicting-head",) if conflict else (("head1",) if j%3==0 else ())
            pin=caller_catalog_pin(binding,w,laws,owner="owner",context="scope")[0]
            cat=issue_law_catalog(binding,w,laws,pin).catalog
            try:truth=oracle(w,laws,q,ex,False)
            except ValueError:truth=None;conflict_fixtures+=1
            kwargs=dict(binding=binding,catalog=cat,pin=pin,laws=laws,caller_exclusions=ex,pairwise_distinct_leaves=False)
            fixtures+=1;full={}
            for mode in modes:
                for cap in caps:
                    r=qualify_nested_sources(w,q,total_work_units=cap,mode=mode,**kwargs)
                    assert r.work_units<=cap and not r.hkb_support_qualified and not r.execution_permitted
                    good=wrong=conflict_stop=0
                    if r.support_complete:
                        got={(v.object,v.head_group):v.status for v in r.candidates}
                        if got!=truth:wrong=1
                        else:good=1
                    elif truth is None and r.base.read is not None and r.base.read.nested is not None and r.base.read.nested.conflicts:
                        conflict_stop=1
                    assert not wrong
                    rows.append(dict(heads=nheads,branching=branching,cap=cap,mode=mode,complete=good,
                        conflict_refused=conflict_stop,wrong=wrong,work=r.work_units,
                        base_work=r.base_work,support_work=r.support_work,witness_work=r.witness_work,
                        positives=sum(v.root_node is not None for v in r.candidates),
                        relations=r.relation_states,states=r.antichain_states))
                    if cap==10000000:
                        full[mode]=r
                        if good:oracle_checks+=1
            if truth is not None:
                a=full["fixed_fit_masks"];b=full["fixed_scalar"]
                assert a.support_complete and b.support_complete
                assert {(v.object,v.head_group):v.status for v in a.candidates}=={(v.object,v.head_group):v.status for v in b.candidates}
                parity+=1
    summary=[]
    for heads in (1,4,16,64,128,"ALL"):
        for cap in caps:
            for mode in modes:
                sub=[r for r in rows if r["cap"]==cap and r["mode"]==mode and (heads=="ALL" or r["heads"]==heads)]
                summary.append(dict(heads=heads,cap=cap,mode=mode,attempts=len(sub),
                    complete=sum(r["complete"] for r in sub),conflict_refused=sum(r["conflict_refused"] for r in sub),
                    wrong=sum(r["wrong"] for r in sub),positives=sum(r["positives"] for r in sub),
                    median_work=median(r["work"] for r in sub),median_base_work=median(r["base_work"] for r in sub),
                    median_support_work=median(r["support_work"] for r in sub),median_witness_work=median(r["witness_work"] for r in sub),
                    median_relations=median(r["relations"] for r in sub),median_states=median(r["states"] for r in sub)))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,fixtures=fixtures,equal_total_runs=len(rows),
                wrong_definitive=sum(r["wrong"] for r in rows),exhaustive_oracle_qualified=oracle_checks,
                fixed_scalar_mask_parity=parity,conflict_fixtures=conflict_fixtures,
                scope="Actual immutable pinned HKB, identical selected-law fit sets, no pairwise leaf disjointness; strict unfiltered proof and independent current witness replay.",
                limits="Fixed candidate bit transport shares exactly compatible subproof states. Strongest fixed scalar runs one candidate bit per actual head group with same exact endpoint dedup and memoization. General shared antichain also included. All total work charged incl strict base and independent witness checks. Variable fit or pairwise strict explicitly ineligible. No HKB/native execution/support authority.",
                summary=summary)
    Path(args.json).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="summary"},indent=2))
    print(json.dumps([r for r in summary if r["heads"]=="ALL"],indent=2))


if __name__=="__main__":main()
