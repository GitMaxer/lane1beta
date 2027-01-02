"""Fresh actual HKB nested DAG source support vs exhaustive proof-tree oracle."""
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
from .nested_source_independence import qualify_nested_sources,verify_source_witnesses
from .test_nested_source_independence import oracle


def fixture(c,seed,kind,nheads):
    rng=random.Random(seed)
    roles=tuple(c.Role(x,"N","N",True) for x in ("h","m","t","r","s","u","g","v"))
    entities={x:"N" for x in "abcdefg"}
    facts=[]
    def f(key,x,p,y,g):facts.append(c.Fact(key,"scope",x,p,y,g))
    for j in range(nheads):f("head-"+str(j),"a","h","d",f"head{j}")
    f("head-dup","a","h","d","head0")
    fit_outer=("fit",) if kind in ("fixed","fixed_correlated") else ("fit-o",)
    fit_inner=("fit",) if kind in ("fixed","fixed_correlated") else ("fit-i",)
    fit_sibling=("fit",) if kind in ("fixed","fixed_correlated") else ("fit-t",)
    fit_alt=("fit",) if kind in ("fixed","fixed_correlated") else ("fit-alt",)
    groups=tuple(f"head{j}" for j in range(nheads))+("fit","fit-o","fit-i","fit-t","fit-alt","src-a","src-b","src-c")
    for role,x,y in (("r","a","b"),("s","b","c"),("u","c","d"),("g","a","e"),("v","a","c")):
        if kind=="variable_crossfit" and role=="s":srcs=("fit-t", "fit-alt")
        elif kind=="fixed_correlated":srcs=("head0","src-a","fit")
        elif kind=="many_alt":srcs=tuple(rng.sample(groups,min(4,len(groups))))
        else:srcs=tuple(rng.sample(groups,min(3,len(groups))))
        for j,g in enumerate(srcs):f(f"{role}-{j}",x,role,y,g)
    if kind=="conflict":f("real-conflict","a","r","f","head0")
    if kind=="no_guard":facts=tuple(x for x in facts if x.role!="g")
    w=c.Map(entities,roles,tuple(facts));p=(("scope",w.scope_versions["scope"]),)
    laws=(c.Law("outer",("m","t"),"h",sources=fit_outer,fit_versions=p),
          c.Law("inner",("r","s"),"m",("g","e"),fit_inner,p),
          c.Law("sibling",("u",),"t",sources=fit_sibling,fit_versions=p))
    if kind in ("many_alt","variable_crossfit","fixed","fixed_correlated"):
        laws+=(c.Law("alternative",("v",),"m",("g","e"),fit_alt,p),)
    laws=list(laws);rng.shuffle(laws)
    return w,tuple(laws),Query("a","h")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--hkb-core",required=True);parser.add_argument("--json",required=True)
    parser.add_argument("--seeds",type=int,default=12);args=parser.parse_args()
    c=load_core(args.hkb_core);binding=bind_hkb_read(c.read)
    caps=(1024,2048,4096,8192,16384,32768,65536,1000000,10000000)
    rows=[];full_parity=oracle_checks=mutations=conflicts=0
    kinds=("fixed","fixed_correlated","variable_crossfit","many_alt","no_guard","conflict")
    for i,kind in enumerate(kinds):
        for j in range(args.seeds):
            nheads=(1,4,8,16)[j%4]
            w,laws,q=fixture(c,68000+100*i+j,kind,nheads)
            pin=caller_catalog_pin(binding,w,laws,owner="owner",context="scope")[0]
            cat=issue_law_catalog(binding,w,laws,pin).catalog
            pairwise=bool(j%2)
            exclusions=("head0",) if j%3==0 else ()
            try:truth=oracle(w,laws,q,exclusions,pairwise)
            except ValueError:truth=None;conflicts+=1
            kwargs=dict(binding=binding,catalog=cat,pin=pin,laws=laws,caller_exclusions=exclusions,
                        pairwise_distinct_leaves=pairwise)
            full={}
            for mode in ("scalar","shared_masks"):
                for cap in caps:
                    r=qualify_nested_sources(w,q,total_work_units=cap,mode=mode,**kwargs)
                    assert r.work_units<=cap and not r.hkb_support_qualified and not r.execution_permitted and not r.write_permitted
                    good=wrong=none=0
                    if r.support_complete:
                        actual={(x.object,x.head_group):x.status for x in r.candidates}
                        if truth!=actual:wrong=1
                        else:good=1
                    elif truth is None and r.base.read is not None and r.base.read.nested is not None and r.base.read.nested.conflicts:
                        none=1
                    assert not wrong
                    rows.append(dict(kind=kind,heads=nheads,pairwise=pairwise,cap=cap,mode=mode,
                         complete=good,conflict_refused=none,wrong=wrong,work=r.work_units,
                         base_work=r.base_work,support_work=r.support_work,witness_work=r.witness_work,
                         positives=sum(x.root_node is not None for x in r.candidates),relations=r.relation_states,
                         states=r.antichain_states,dominated=r.dominated_states))
                    if cap==10000000:full[mode]=r
            a,b=full.values()
            if truth is not None:
                assert a.support_complete and b.support_complete
                assert {(v.object,v.head_group):v.status for v in a.candidates}=={(v.object,v.head_group):v.status for v in b.candidates}
                full_parity+=1;oracle_checks+=2
                good=next((x for x in b.candidates if x.root_node is not None),None)
                if good:
                    base=b.base.read.nested
                    bad=replace(good,head_group="forged")
                    cs=tuple(bad if x==good else x for x in b.candidates)
                    assert not verify_source_witnesses(base.view,laws,base,cs,b.nodes,exclusions,pairwise,max_work_units=100000).ok
                    mutations+=1
            else:
                assert not a.support_complete and not b.support_complete
    summary=[]
    for kind in (*kinds,"ALL"):
        for heads in (1,4,8,16,"ALL"):
            for pairwise in (False,True,"ALL"):
                for cap in caps:
                    for mode in ("scalar","shared_masks"):
                        sub=[r for r in rows if r["cap"]==cap and r["mode"]==mode
                             and (kind=="ALL" or r["kind"]==kind) and (heads=="ALL" or r["heads"]==heads)
                             and (pairwise=="ALL" or r["pairwise"]==pairwise)]
                        if not sub:continue
                        summary.append(dict(kind=kind,heads=heads,pairwise=pairwise,cap=cap,mode=mode,
                            attempts=len(sub),complete=sum(r["complete"] for r in sub),
                            conflict_refused=sum(r["conflict_refused"] for r in sub),wrong=sum(r["wrong"] for r in sub),
                            positives=sum(r["positives"] for r in sub),median_work=median(r["work"] for r in sub),
                            median_base_work=median(r["base_work"] for r in sub),median_support_work=median(r["support_work"] for r in sub),
                            median_witness_work=median(r["witness_work"] for r in sub),
                            median_relations=median(r["relations"] for r in sub),median_states=median(r["states"] for r in sub)))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,fixtures=len(kinds)*args.seeds,
                equal_total_runs=len(rows),wrong_definitive=sum(r["wrong"] for r in rows),
                exhaustive_oracle_qualified=oracle_checks,full_scalar_shared_parity=full_parity,
                conflict_fixtures=conflicts,tampered_witnesses_rejected=mutations,
                scope="Actual immutable pinned HKB, explicit authorized acyclic law declarations, strict unfiltered catalog/leaf/replay proof, conditional diagnostic only.",
                limits="No fact filtering. Every body/guard source avoids excluded head group and global union of selected fit groups including sibling subproofs. Pairwise strict variant optional. Shared source-mask antichain vs strongest memoized repeated scalar per actual head group. Work includes strict base qualification, exact support and independent source witness replay. No HKB/native support authority.",
                summary=summary)
    Path(args.json).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="summary"},indent=2))
    print(json.dumps([r for r in summary if r["kind"]=="ALL" and r["heads"]=="ALL" and r["pairwise"]=="ALL"],indent=2))


if __name__=="__main__":main()
