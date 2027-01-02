"""Actual HKB fact-only FAST dispatch vs strongest generic one-slot extraction."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
from statistics import median

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .law_catalog import caller_catalog_pin,issue_law_catalog,_Invalid,_Limit
from .fact_dispatch import (FactOnlyQuery,FactBudget,FactOnlyRead,read_fact_only,
                            verify_fact_only,verify_fact_only_raw,_prepare,_meter)
from .extraction import GraphRequest,ExtractionBudget,extract_view


def fixture(c,seed,kind):
    rng=random.Random(seed)
    n={"missing":0,"single":1,"duplicate":2,"conflict":2,"multi16":16,"multi128":128}[kind]
    functional=kind not in ("multi16","multi128")
    entities={"a":"N","b":"N","c":"N","guard":"N"}
    entities.update({f"x{i}":"N" for i in range(128)})
    roles=[c.Role("h","N","N",functional),c.Role("p","N","N",True),c.Role("g","N","N",True)]
    facts=[]
    for i in range(n):
        obj="b" if kind in ("single","duplicate") else ("b" if i==0 else "c") if kind=="conflict" else f"x{i}"
        facts.append(c.Fact(f"row-{i:04d}","ctx","a","h",obj,f"source-{i}"))
    facts.extend((c.Fact("other-scope","other","a","h","c","s-other"),
                  c.Fact("actual-guard","ctx","a","g","guard","s-g"),
                  c.Fact("body","ctx","a","p","c","s-body")))
    laws=[]
    n_comp=(0,1,4,16)[seed%4]
    for i in range(n_comp):
        laws.append(c.Law(f"L{i:02d}",("p",),"h",("g","guard") if i%2 else None,
                          fit_versions=(("ctx","old"),) if i%3==0 else ()))
    for i in range(32):
        p=f"noise{i}";roles.append(c.Role(p,"N","N",True));laws.append(c.Law(f"noise{i}",("p",),p))
    for i in range((0,100,1000)[seed%3]):
        facts.append(c.Fact(f"noise-row-{i:04d}","ctx",f"x{i%128}",f"noise{i%32}","c",f"noise-source-{i}"))
    rng.shuffle(facts);rng.shuffle(laws)
    w=c.Map(entities,tuple(roles),tuple(facts));q=FactOnlyQuery("a","h","observed_fact_only")
    # Independent truth based on complete actual Map facts, evaluation only.
    expected=tuple((f.key,f.obj,f.source) for f in w.facts if f.scope=="ctx" and f.subject=="a" and f.role=="h")
    status="missing" if not expected else "conflict" if functional and len({v for _,v,_ in expected})>1 else "observed"
    competitors=tuple(sorted(l.key for l in laws if l.head=="h"))
    return w,tuple(laws),q,(status,expected,competitors)


def read_generic(catalog,w,pin,q,budget):
    # Same exact explicit current intent/catalog competitor admission as FAST;
    # smallest possible generic graph extraction (one role, one seed, depth 1,
    # no geometry, no domain dispatch table). Identical independent fact replay.
    m=_meter(budget)
    def fail(reason):
        return FactOnlyRead(q,pin,"deferred",reason,None,(),(),m.work,False)
    try:_,keys=_prepare(catalog,w,pin,q,budget,m)
    except (_Invalid,_Limit,ValueError,TypeError,KeyError,AttributeError) as e:return fail(str(e))
    rem=budget.max_work_units-m.work
    v=extract_view(w,GraphRequest(pin.owner,pin.generation,pin.context,(q.predicate,),depth=1,
                   subjects=(q.subject,),expected_scope_version=pin.scope_version,domain_dispatch=False),
                   ExtractionBudget(max_work_units=rem,max_seeds=1,max_roles=1,max_role_checks=1,
                                    max_lookups=1,max_rows=budget.max_rows,max_edges=budget.max_rows,
                                    max_nodes=budget.max_nodes),owner=pin.owner)
    m.charge(v.cost.work_units)
    if not v.complete or len(v.slots)!=1:return fail(v.reason)
    return FactOnlyRead(q,pin,v.slots[0].status,"current_observations_only",v.slots[0],
                        v.edges,keys,m.work,True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--hkb-core",required=True);parser.add_argument("--json",required=True)
    parser.add_argument("--seeds",type=int,default=12);args=parser.parse_args()
    c=load_core(args.hkb_core);binding=bind_hkb_read(c.read)
    caps=(16,24,32,48,64,96,256,512,1024,2048,4096,10000)
    rows=[];raw_parity=mutations=0
    for kind in ("missing","single","duplicate","conflict","multi16","multi128"):
        for j in range(args.seeds):
            w,laws,q,truth=fixture(c,66000+j+100*("missing","single","duplicate","conflict","multi16","multi128").index(kind),kind)
            pin,pinwork=caller_catalog_pin(binding,w,laws,owner="owner",context="ctx")
            issued=issue_law_catalog(binding,w,laws,pin);assert issued.catalog
            cat=issued.catalog;init=pinwork+issued.work_units
            full=read_fact_only(cat,w,pin,q,FactBudget(max_work_units=10000))
            assert full.complete_observation_slot
            assert verify_fact_only_raw(binding,w,laws,pin,q,full,FactBudget(max_work_units=10000)).ok
            raw_parity+=1
            for bad in (replace(full,logical_conclusion_qualified=True),
                        replace(full,competing_law_keys=full.competing_law_keys+("fake",)),
                        replace(full,slot=replace(full.slot,status="truncated"))):
                assert not verify_fact_only_raw(binding,w,laws,pin,q,bad,FactBudget(max_work_units=10000)).ok
                mutations+=1
            for admission in ("warm","cold_raw"):
                for cap in caps:
                    for mode in ("fast","generic"):
                        # Warm already-authorized handle; cold raw includes new
                        # authorization/issuance and independent raw verification.
                        setup=0 if admission=="warm" else init
                        if setup>cap:
                            rows.append(dict(kind=kind,admission=admission,cap=cap,mode=mode,correct=0,wrong=0,work=cap));continue
                        b=FactBudget(max_work_units=cap-setup)
                        r=(read_fact_only if mode=="fast" else read_generic)(cat,w,pin,q,b)
                        work=setup+r.work_units;correct=wrong=0
                        if r.complete_observation_slot:
                            actual=(r.status,tuple((e.id,e.object,e.source) for e in r.observations),r.competing_law_keys)
                            assert not r.logical_conclusion_qualified and not r.laws_evaluated
                            if actual!=truth:wrong=1
                            else:
                                b=replace(b,max_work_units=cap-work)
                                check=(verify_fact_only(cat,w,pin,q,r,b) if admission=="warm"
                                       else verify_fact_only_raw(binding,w,laws,pin,q,r,b))
                                work+=check.work_units;correct=int(check.ok)
                        assert work<=cap
                        rows.append(dict(kind=kind,admission=admission,cap=cap,mode=mode,
                                         correct=correct,wrong=wrong,work=work))
    summary=[]
    for kind in ("missing","single","duplicate","conflict","multi16","multi128","ALL"):
        for admission in ("warm","cold_raw"):
            for cap in caps:
                for mode in ("fast","generic"):
                    sub=[r for r in rows if r["admission"]==admission and r["cap"]==cap and r["mode"]==mode
                         and (kind=="ALL" or r["kind"]==kind)]
                    summary.append(dict(kind=kind,admission=admission,cap=cap,mode=mode,
                                        attempts=len(sub),correct=sum(r["correct"] for r in sub),
                                        wrong=sum(r["wrong"] for r in sub),median_work=median(r["work"] for r in sub)))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,fixtures=raw_parity,
                equal_total_runs=len(rows),wrong_definitive=sum(r["wrong"] for r in rows),
                independent_raw_verifications=raw_parity,tampered_receipts_rejected=mutations,
                scope="Actual immutable pinned HKB Maps; explicit observed-facts-only intent, no logic inference, no native claim; all direct-head competitors exposed.",
                limits="Warm trusted complete catalog charged per fact read and independent current exact-slot verification. Cold charges authorization pin+full issue+same read+independent raw full catalog verifier. Generic strongest one-slot extraction same intent/competitor admission and same verifier, no hidden topology. No claim compared to bare HKB lookup without receipts.",
                summary=summary)
    assert report["wrong_definitive"]==0
    Path(args.json).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="summary"},indent=2))
    print(json.dumps([r for r in summary if r["kind"]=="ALL"],indent=2))


if __name__=="__main__":main()
