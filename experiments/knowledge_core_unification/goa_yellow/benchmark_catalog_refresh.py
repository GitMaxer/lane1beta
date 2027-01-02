"""Actual HKB Map revisions, exact declaration refresh vs fresh issuance."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

from .benchmark_extraction import load_core
from .benchmark_law_catalog import fixture,oracle,CB,NB,VB
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .law_catalog import caller_catalog_pin,issue_law_catalog,nested_from_catalog,verify_selection_scan
from .catalog_refresh import prepare_catalog_refresh,refresh_catalog_exact
from .nested_reasoning import verify_nested_witnesses


def _truth(w,laws,q):
    # Independent actual declaration fixed point to decide reachable stale
    # law pins. Non-stale results use separate finite bottom-up closure oracle.
    roles={q.predicate}
    while True:
        grown=roles|{p for l in laws if l.head in roles for p in l.path}
        if grown==roles:break
        roles=grown
    if any(w.scope_versions.get(s)!=v for l in laws if l.head in roles for s,v in l.fit_versions):
        return "stale",{}
    return oracle(w,laws,q)


def steps(c,seed,noise,mixed):
    w,laws,queries=fixture(c,seed,noise)
    entities=tuple(w.entities)
    w=w.revise(add=(c.Fact("fit-seed","fit",entities[0],"z",entities[1],"fit-source"),))
    laws=tuple(replace(l,fit_versions=(("fit",w.scope_versions["fit"]),)) for l in laws)
    states=[]
    for i in range(8):
        if i:
            if mixed and i==3:
                # A genuinely newly authorized competitor; no refresh possible.
                h=queries[i].predicate;group=h[1:]
                laws+= (c.Law("new_competitor",("alt"+group,),h,
                              fit_versions=(("fit",w.scope_versions["fit"]),)),)
            elif mixed and i==4:
                laws=tuple(l for l in laws if l.key!="new_competitor")
            elif mixed and i==5:
                # Signature change remains well-typed; existing fit scope hashes
                # change and are intentionally not silently repinned.
                roles=tuple(replace(r,functional=False) if r.name=="h0" else r for r in w.roles)
                w=c.Map(w.entities,roles,w.facts)
            elif mixed and i==6:
                # Explicit caller reauthorization with fresh fit versions is a
                # changed catalog declaration, not a refresh optimization.
                laws=tuple(replace(l,fit_versions=(("fit",w.scope_versions["fit"]),)) for l in laws)
            elif mixed and i==7:
                w=w.revise(retract=("fit-seed",),add=(c.Fact("fit-revised","fit",entities[0],"z",entities[1],"new-fit"),))
            else:
                q=queries[i];g="g"+q.predicate[1:]
                old=w.lookup("scope",q.subject,g)
                current=old[0].obj if old else "disabled"
                if i%2:
                    val="disabled" if current=="enabled" else "enabled"
                    w=w.revise(retract=tuple(x.key for x in old),
                               add=(c.Fact(f"guard-rev-{i}","scope",q.subject,g,val,f"guard-source-{i}"),))
                else:
                    # Other scope changed, exact global generation still different.
                    w=w.revise(add=(c.Fact(f"unrelated-{i}","other",entities[0],"z",entities[1],f"s-{i}"),))
        qs=tuple(queries[(2*i+j)%len(queries)] for j in range(2))
        states.append((w,laws,qs,tuple(_truth(w,laws,q) for q in qs)))
    return states


def full_parity(binding,states):
    plan=None;counts=Counter();fresh_work=refresh_work=0
    for w,laws,qs,truth in states:
        p,pinwork=caller_catalog_pin(binding,w,laws,owner="owner",context="scope",budget=CB)
        fresh=issue_law_catalog(binding,w,laws,p,CB);assert fresh.catalog
        fresh_work+=pinwork+fresh.work_units
        refresh_work+=pinwork
        if plan is not None:
            result=refresh_catalog_exact(plan,w,laws,p,CB)
            counts[result.status]+=1;refresh_work+=result.work_units
        else:result=None
        if result is None or result.catalog is None:
            issued=issue_law_catalog(binding,w,laws,p,CB);assert issued.catalog
            refresh_work+=issued.work_units
            prepared=prepare_catalog_refresh(issued.catalog,CB);assert prepared.plan
            refresh_work+=prepared.work_units;plan=prepared.plan;catalog=issued.catalog
        else:
            plan=result.plan;catalog=result.catalog
            counts["changed_role_laws"]+=result.affected_declarations_rechecked
            counts["stale_fit_pairs"]+=len(result.stale_fit_pairs)
            assert result.catalog._declarations is plan._catalog._declarations
        for q,expected in zip(qs,truth):
            a=catalog.select(w,p,q.predicate,CB)
            b=fresh.catalog.select(w,p,q.predicate,CB)
            assert (a.status,a.reason,a.declarations,a.dependency_roles)==(b.status,b.reason,b.declarations,b.dependency_roles)
            if a.complete:
                assert verify_selection_scan(binding,w,laws,p,a,expected_predicate=q.predicate,budget=CB).ok
                counts["independent_current_closure"]+=1
            else:
                assert a.reason=="stale_reachable_law" and expected[0]=="stale"
                counts["stale_refusals"]+=1
            counts["selection_parity"]+=1
    return counts,fresh_work,refresh_work


def run(binding,states,pins,cap,mode):
    total=0;good=stale=wrong=attempts=versions=0;plan=None;counts=Counter()
    for (w,laws,qs,truth),(p,pinwork) in zip(states,pins):
        if pinwork>cap-total:total=cap;break
        total+=pinwork
        if mode=="refresh" and plan is not None:
            result=refresh_catalog_exact(plan,w,laws,p,replace(CB,max_work_units=cap-total))
            total+=result.work_units
            counts[result.status]+=1
            if result.catalog is not None:
                catalog=result.catalog;plan=result.plan
            elif result.status=="rebuild_required":
                catalog=None;plan=None
            else:
                # No partial current catalog; don't query stale old handle.
                break
        else:catalog=None
        if catalog is None:
            issue=issue_law_catalog(binding,w,laws,p,replace(CB,max_work_units=cap-total))
            total+=issue.work_units
            if issue.catalog is None:break
            catalog=issue.catalog
            counts["issued"]+=1
            if mode=="refresh":
                prepared=prepare_catalog_refresh(catalog,replace(CB,max_work_units=cap-total))
                total+=prepared.work_units;plan=prepared.plan
        versions+=1
        for q,expected in zip(qs,truth):
            if total==cap:break
            attempts+=1
            result=nested_from_catalog(catalog,w,p,q,total_work_units=cap-total,
                                       catalog_budget=CB,nested_budget=NB)
            total+=result.work_units
            assert total<=cap and not result.execution_permitted and not result.write_permitted
            if result.selection.reason=="stale_reachable_law":
                if expected[0]=="stale":stale+=1
                else:wrong+=1
                continue
            if result.nested is None:continue
            n=result.nested
            if n.status not in ("fact","conditional_derived","refused","unknown") or (not n.complete and n.status!="refused"):
                continue
            if n.status=="refused" and not n.conflicts:continue
            observed={v.object:v.status for v in n.values}
            if (n.status,observed)!=expected:wrong+=1;continue
            check=verify_nested_witnesses(w,n,result.selection.materialize(binding),owner=p.owner,
                               verification_budget=replace(VB,max_work_units=cap-total))
            total+=check.work;assert total<=cap
            if check.ok:good+=1
        if total==cap:break
    return dict(correct=good,stale_refused=stale,wrong=wrong,work=total,attempts=attempts,
                versions=versions,counts=dict(counts))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--hkb-core",required=True);parser.add_argument("--json",required=True)
    parser.add_argument("--seeds",type=int,default=8)
    args=parser.parse_args();c=load_core(args.hkb_core);binding=bind_hkb_read(c.read)
    caps=(4096,8192,16384,32768,65536,131072,262144,1000000)
    rows=[];allcounts=Counter();eng=[]
    for mixed in (False,True):
        for noise in (0,64,256):
            for j in range(args.seeds):
                states=steps(c,64600+1000*int(mixed)+noise*100+j,noise,mixed)
                counts,fw,rw=full_parity(binding,states);allcounts.update(counts)
                eng.append(dict(mixed=mixed,noise=noise,fresh=fw,refresh=rw))
                pins=[caller_catalog_pin(binding,w,laws,owner="owner",context="scope",budget=CB)
                      for w,laws,_,_ in states]
                for cap in caps:
                    for mode in ("fresh","refresh"):
                        result=run(binding,states,pins,cap,mode)
                        rows.append(dict(mixed=mixed,noise=noise,cap=cap,mode=mode,**result))
    summary=[];engineering=[]
    for mixed in (False,True,"ALL"):
        for noise in (0,64,256,"ALL"):
            es=[r for r in eng if (mixed=="ALL" or r["mixed"]==mixed) and (noise=="ALL" or r["noise"]==noise)]
            engineering.append(dict(mixed=mixed,noise=noise,fixtures=len(es),
                  median_fresh=median(r["fresh"] for r in es),median_refresh=median(r["refresh"] for r in es)))
            for cap in caps:
                for mode in ("fresh","refresh"):
                    sub=[r for r in rows if r["mode"]==mode and r["cap"]==cap and
                         (mixed=="ALL" or r["mixed"]==mixed) and (noise=="ALL" or r["noise"]==noise)]
                    summary.append(dict(mixed=mixed,noise=noise,cap=cap,mode=mode,opportunities=len(sub)*16,
                         correct=sum(r["correct"] for r in sub),stale_refused=sum(r["stale_refused"] for r in sub),
                         wrong=sum(r["wrong"] for r in sub),versions=sum(r["versions"] for r in sub),
                         attempted=sum(r["attempts"] for r in sub),median_work=median(r["work"] for r in sub)))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,fixtures=len(eng),revisions=len(eng)*8,
                equal_total_runs=len(rows),wrong_definitive=sum(r["wrong"] for r in rows),
                independent_full_parity=dict(allcounts),engineering=engineering,summary=summary,
                limits="Actual Map revisions, actual unchanged or changed explicit complete Law declarations. Full pooled cost includes current caller pin prep, fresh/refresh admission, one-time refresh plan (rebuild on changed declarations), selected law closure, materialization, nested logical inference and independent current witness verification. Fit-stale refusal separately counted; no fact/proof/guard truth reuse, no law auto-repin.")
    assert report["wrong_definitive"]==0
    Path(args.json).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("summary","engineering")},indent=2))
    print(json.dumps([r for r in summary if r["noise"]=="ALL"],indent=2))
    print(json.dumps(engineering,indent=2))


if __name__=="__main__":main()
