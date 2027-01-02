"""Fresh actual HKB maps, equal cumulative query-work caps, no observation cache."""
import argparse
from collections import defaultdict, Counter
from dataclasses import replace
import json
from pathlib import Path
import random
from statistics import median

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read, PINNED_CORE_SHA256
from .law_catalog import (CatalogBudget,caller_catalog_pin,issue_law_catalog,
          nested_from_catalog,verify_selection_scan,select_laws_scan)
from .nested_reasoning import NestedBudget,verify_nested_witnesses
from .proofs import Query
from .extraction import ExtractionBudget

CB=CatalogBudget(max_work_units=1000000,max_catalog_laws=1024)
NB=NestedBudget(max_work_units=1000000,max_laws=32)
VB=ExtractionBudget(max_work_units=1000000,max_roles=128,max_role_checks=4096,
                    max_lookups=4096,max_rows=4096,max_edges=4096,max_nodes=2048)


def fixture(c,seed,noise):
    rng=random.Random(seed)
    roles=[c.Role("z","N","N",True)]
    entities={"enabled":"N","disabled":"N"}
    facts=[];laws=[];queries=[]
    for i in range(4):
        for p in ("h","m","l","r","alt","g"):
            roles.append(c.Role(p+str(i),"N","N",True))
        laws += [c.Law("outer"+str(i),("m"+str(i),),"h"+str(i)),
                 c.Law("inner"+str(i),("l"+str(i),"r"+str(i)),"m"+str(i)),
                 c.Law("alt"+str(i),("alt"+str(i),),"h"+str(i),("g"+str(i),"enabled"))]
    for j in range(16):
        i=j%4;mode=(j//4+i)%4
        a,b,d,e=(f"{p}{seed}_{j}" for p in ("a","b","d","e"))
        entities.update({x:"N" for x in (a,b,d,e)})
        def put(label,x,p,y):facts.append(c.Fact(f"{j}_{label}","scope",x,p+str(i),y,f"source-{label}"))
        if mode!=3:
            put("link",a,"l",b);put("target",b,"r",d)
        if mode==0:
            put("direct",a,"h",d);put("alt",a,"alt",d);put("guard",a,"g","enabled")
        elif mode==1:
            put("alt",a,"alt",e);put("guard",a,"g","disabled")
        elif mode==2:
            put("alt",a,"alt",e);put("guard",a,"g","enabled")
        else:put("guard",a,"g","disabled")
        queries.append(Query(a,"h"+str(i)))
    for k in range(noise):
        p="noise"+str(k)
        roles.append(c.Role(p,"N","N",True))
        laws.append(c.Law("noise"+str(k),("z",),p))
    world=c.Map(entities,tuple(roles),tuple(facts))
    laws=[replace(l,fit_versions=(("scope",world.scope_versions["scope"]),)) for l in laws]
    rng.shuffle(laws);rng.shuffle(queries)
    return world,tuple(laws),queries


def oracle(world,laws,q):
    # Independent finite closure: compute all declared relations bottom-up for
    # every current entity. Never use production dependency selection/memoization.
    obs=defaultdict(set);heads=defaultdict(list);deps={r.name:set() for r in world.roles}
    for f in world.facts:
        if f.scope=="scope":obs[f.subject,f.role].add(f.obj)
    for l in laws:
        deps[l.head].update(l.path);heads[l.head].append(l)
    order=[]
    while deps:
        ready=[p for p,ps in deps.items() if not ps]
        assert ready
        order.extend(ready)
        for p in ready:del deps[p]
        for ds in deps.values():ds.difference_update(ready)
    table={}
    for p in order:
        for x,t in world.entities.items():
            direct=set(obs[x,p]);out=set(direct);bad=len(out)>1 and world.schema[p].functional
            for l in heads[p]:
                if bad:break
                if l.guard:
                    gp,gv=l.guard
                    if len(obs[x,gp])>1:bad=True;break
                    if gv not in obs[x,gp]:continue
                frontier={x}
                for pred in l.path:
                    nxt=set()
                    for y in frontier:
                        vs,_,conflict=table[y,pred]
                        if conflict:bad=True;break
                        nxt.update(vs)
                    if bad:break
                    frontier=nxt
                if bad:break
                out.update(frontier)
                if len(out)>1 and world.schema[p].functional:bad=True
            table[x,p]=(out,direct,bad)
    values,direct,conflict=table[q.subject,q.predicate]
    if conflict:return "refused",{}
    if not values:return "unknown",{}
    return ("fact" if values<=direct else "conditional_derived",
            {v:"observed" if v in direct else "conditional" for v in values})


def run(binding,w,laws,pin,pin_work,queries,expected,cap,mode):
    # Full caller snapshot authorization preparation charged in both arms.
    total=min(pin_work,cap);accepted=0;wrong=0;attempts=0;statuses=Counter()
    if total==cap:return accepted,wrong,total,attempts,statuses
    catalog=None
    if mode in ("indexed","warm_scan"):
        issued=issue_law_catalog(binding,w,laws,pin,replace(CB,max_work_units=cap-total),indexed=mode=="indexed")
        total+=issued.work_units
        catalog=issued.catalog
        if catalog is None:return accepted,wrong,total,attempts,statuses
    for q,truth in zip(queries,expected):
        if total==cap: break
        attempts+=1
        if mode in ("indexed","warm_scan"):
            result=nested_from_catalog(catalog,w,pin,q,total_work_units=cap-total,
                                       catalog_budget=CB,nested_budget=NB)
        else:
            result=nested_from_catalog(None,w,pin,q,total_work_units=cap-total,
                                       cold_laws=laws,binding=binding,catalog_budget=CB,nested_budget=NB)
        total+=result.work_units
        assert total<=cap and not result.execution_permitted and not result.write_permitted
        if result.nested is None:
            statuses[result.status]+=1;continue
        n=result.nested
        if n.status not in ("fact","conditional_derived","refused","unknown") or not n.complete and n.status!="refused":
            statuses[n.status]+=1;continue
        # A refusal from an invalid/budget engine is not an oracle conflict.
        if n.status=="refused" and not n.conflicts:
            statuses["unqualified_refusal"]+=1;continue
        expected_status,expected_values=truth
        observed={v.object:v.status for v in n.values}
        if (n.status,observed)!=(expected_status,expected_values):
            wrong+=1;continue
        # Mandatory independent current witness verification within same cap.
        verify=verify_nested_witnesses(w,n,result.selection.materialize(binding),
                           owner=pin.owner,verification_budget=replace(VB,max_work_units=cap-total))
        total+=verify.work
        assert total<=cap
        if verify.ok:accepted+=1;statuses[n.status]+=1
        else:statuses["witness_deferred"]+=1
    return accepted,wrong,total,attempts,statuses


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--hkb-core",required=True)
    parser.add_argument("--json",required=True)
    parser.add_argument("--seeds",type=int,default=12)
    args=parser.parse_args()
    c=load_core(args.hkb_core);binding=bind_hkb_read(c.read)
    caps=(512,1024,2048,4096,8192,16384,32768,65536,1000000)
    rows=[];verified=mutations=0;fixture_count=0;full_query_count=0
    for noise in (0,12,64,256):
        for j in range(args.seeds):
            w,laws,queries=fixture(c,61000+noise*100+j,noise)
            pin,pinwork=caller_catalog_pin(binding,w,laws,owner="owner",context="scope",budget=CB)
            issued=issue_law_catalog(binding,w,laws,pin,CB);assert issued.catalog
            expected=[oracle(w,laws,q) for q in queries]
            fixture_count+=1
            for q in queries:
                x=issued.catalog.select(w,pin,q.predicate,CB)
                y=select_laws_scan(binding,w,laws,pin,q.predicate,CB)
                assert x.complete and y.complete and x.declarations==y.declarations and x.dependency_roles==y.dependency_roles
                v=verify_selection_scan(binding,w,laws,pin,x,expected_predicate=q.predicate,budget=CB)
                assert v.ok;verified+=1
                for bad in (replace(x,declarations=x.declarations[:-1]),
                            replace(x,dependency_roles=x.dependency_roles[:-1]),
                            replace(x,dependency_depth=x.dependency_depth+1),
                            replace(x,complete=False)):
                    assert not verify_selection_scan(binding,w,laws,pin,bad,expected_predicate=q.predicate,budget=CB).ok
                    mutations+=1
            for n in (1,4,16):
                full_query_count+=n
                for cap in caps:
                    for mode in ("indexed","warm_scan","scan"):
                        ok,wrong,work,attempts,statuses=run(binding,w,laws,pin,pinwork,
                                    queries[:n],expected[:n],cap,mode)
                        rows.append(dict(noise=noise,n=n,cap=cap,mode=mode,attempts=attempts,
                                         correct=ok,wrong=wrong,work=work,statuses=dict(statuses)))
    summary=[]
    for noise in (0,12,64,256,"ALL"):
        for n in (1,4,16):
            for cap in caps:
                for mode in ("indexed","warm_scan","scan"):
                    subset=[r for r in rows if r["mode"]==mode and r["n"]==n and r["cap"]==cap
                            and (noise=="ALL" or r["noise"]==noise)]
                    summary.append(dict(noise=noise,n=n,cap=cap,mode=mode,
                        queries=len(subset)*n,correct=sum(r["correct"] for r in subset),
                        wrong=sum(r["wrong"] for r in subset),
                        median_work=median(r["work"] for r in subset),
                        attempted=sum(r["attempts"] for r in subset)))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,fixtures=fixture_count,shared_catalog_queries=full_query_count,
                equal_total_runs=len(rows),wrong_definitive=sum(r["wrong"] for r in rows),
                independent_selection_parity=verified,tampered_selections_rejected=mutations,
                scope="actual pinned HKB, synthetic independent maps; complete explicit catalog declarations only",
                limits="Same cumulative deterministic cap includes caller authorization preparation, catalog issue/scan, selection, materialization, nested reasoning and actual witness verification. Indexed retains declarations only; strong warm_scan shares verified snapshot and rebuilds transient index from all declarations per query, cold scan revalidates, no repeated query pairs or facts/results cache. Unrelated stale valid declarations allowed; relevant stale/cycle refuses. Independent raw selection verifier evaluated separately.",
                summary=summary)
    assert report["wrong_definitive"]==0
    Path(args.json).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="summary"},indent=2))
    print(json.dumps([r for r in summary if r["noise"]=="ALL"],indent=2))


if __name__=="__main__":main()
