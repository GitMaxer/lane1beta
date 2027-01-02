"""Fresh cumulative-cap recurrent lease vs ordinary re-verify and path plan."""
import argparse
from collections import Counter,defaultdict
from dataclasses import replace
import json
from pathlib import Path
import random
from statistics import median

from .benchmark_extraction import load_core,PINNED_CORE_SHA256
from .benchmark_path_extraction import (BASE,CAPS,KINDS,OWNER,SCOPE,make_fixture,
                                        oracle_class,one_shot,proof_class)
from .extraction import GraphRequest,extract_view,extend_view,verify_current_view
from .hkb_direct import bind_hkb_read
from .proofs import Rule,reason_recurrently,Expansion
from .verified_map_lease import QueryToken,issue_verified_lease


def recurrent_final(world,laws,query,p,cap,split,binding,leased):
    tw=2+sum(2+len(l.path)+(2 if l.guard else 0) for l in laws)
    if tw>cap:
        return ("unresolved",()),0,"type_budget",0,0,0,0
    rules=tuple(Rule.from_hkb(world,l,query.subject) for l in laws)
    request=GraphRequest(OWNER,world.version,SCOPE,(p.head,),1,subjects=(query.subject,),
                         expected_scope_version=world.scope_versions[SCOPE],
                         domain_dispatch=False)
    initial=extract_view(world,request,replace(BASE,max_work_units=cap-tw),owner=OWNER)
    initial=replace(initial,roles=p.roles,complete=False,reason="head_only_seed")
    pre=tw+initial.cost.work_units
    token=QueryToken(p.digest)
    if leased:
        issued=issue_verified_lease(binding,world,initial,
                                    replace(BASE,max_work_units=cap-pre),owner=OWNER,token=token)
        iw=issued.work_units
        lease=issued.lease
        if lease is None:
            return ("unresolved",()),pre+iw,issued.status,iw,0,0,0
    else:
        verified=verify_current_view(world,initial,replace(BASE,max_work_units=cap-pre),owner=OWNER)
        iw=verified.work_units
        if not verified.ok:
            return ("unresolved",()),pre+iw,verified.reason,iw,0,0,0
        lease=None
    spent=pre+iw
    remain=cap-spent
    # Reserve the same fixed fraction of actual remaining pooled units for the
    # mandatory final independent validation; unused recurrent units add back.
    reserve=remain*split[0]//split[1]
    views={initial.view_digest:initial}
    extension_work=0
    extensions=0

    def expand(old,missing,left):
        nonlocal extension_work,extensions
        targets=tuple((k.subject,k.predicate) for k in missing)
        if leased:
            x=lease.extend(world,targets,BASE,owner=OWNER,token=token,
                           expected_view=old,max_total_work_units=left)
            w=x.work_units
        else:
            x=extend_view(world,old,targets,BASE,owner=OWNER,verification_budget=BASE,
                          max_total_work_units=left)
            w=x.work_units
        assert w<=left
        extension_work+=w;extensions+=1
        views[x.view.view_digest]=x.view
        if x.status=="refused":
            return Expansion(old,w,"extension_refused")
        if x.view.view_digest==old.view_digest:
            return Expansion(old,w,"no_progress")
        return Expansion(x.view,w)

    trace=reason_recurrently(initial,query,rules,current_owner=OWNER,current_generation=world.version,
                              current_scope_version=world.scope_versions[SCOPE],
                              current_law_versions=world.scope_versions,budget=remain-reserve,
                              expand=expand,max_rounds=8,force_rules=True,shared_prefix=True)
    spent+=trace.work
    final_view=views[trace.final.view_digest]
    # The generic reasoner may abandon an expansion before consuming it. A
    # lease cannot retroactively certify an earlier semantic result against
    # its newer local view; finalize the actual current view but defer proof.
    matched=True
    if leased:
        if final_view is not lease.view:
            matched=False
            final_view=lease.view
        f=lease.finalize(world,replace(BASE,max_work_units=cap-spent),owner=OWNER,
                         token=token,expected_view=final_view)
        fw=f.work_units;ok=f.ok;stop=f.reason
    else:
        f=verify_current_view(world,final_view,replace(BASE,max_work_units=cap-spent),
                              owner=OWNER)
        fw=f.work_units;ok=f.ok;stop=f.reason
    spent+=fw
    assert spent<=cap
    if not ok or not matched:
        return ("unresolved",()),spent,stop if not ok else "unconsumed_extension",iw,extension_work,fw,extensions
    return proof_class(trace.final),spent,trace.final.status,iw,extension_work,fw,extensions


def randomized_relaxation_panel(core,binding,seeds=40):
    """Actual Map, random cycles/shortcuts and monotonic slot parity."""
    result=[]
    for seed in range(41000,41000+seeds):
        rng=random.Random(seed)
        entities={str(i):"N" for i in range(15)}
        roles=(core.Role("r","N","N",False),core.Role("s","N","N",False))
        facts=tuple(core.Fact(f"k{i:03}",SCOPE,str(rng.randrange(15)),
                              rng.choice(("r","s")),str(rng.randrange(15)),str(rng.randrange(4)))
                    for i in range(90))
        world=core.Map(entities,roles,facts)
        q=GraphRequest(OWNER,world.version,SCOPE,("r",),1,subjects=("0",),
                       domain_dispatch=False)
        initial=extract_view(world,q,BASE,owner=OWNER)
        initial=replace(initial,roles=("r","s"),complete=False,reason="random_seed_view")
        token=QueryToken(f"random-{seed}")
        i=issue_verified_lease(binding,world,initial,BASE,owner=OWNER,token=token)
        assert i.lease is not None
        lease=i.lease; ordinary=initial
        rounds=0;slots_checked=0
        for _ in range(8):
            v=verify_current_view(world,ordinary,BASE,owner=OWNER)
            assert v.ok
            known={(s.subject,s.predicate) for s in ordinary.slots if s.status!="truncated"}
            missing=[(n,r) for n,_ in v.reached for r in ("r","s") if (n,r) not in known]
            if not missing:
                break
            targets=tuple(rng.sample(missing,min(len(missing),1+rng.randrange(3))))
            o=extend_view(world,ordinary,targets,BASE,owner=OWNER)
            l=lease.extend(world,targets,BASE,owner=OWNER,token=token,expected_view=lease.view)
            assert (o.view.edges,o.view.slots)==(l.view.edges,l.view.slots),(seed,targets)
            ordinary=o.view
            rounds+=1;slots_checked+=len(l.view.slots)
        f=lease.finalize(world,BASE,owner=OWNER,token=token,expected_view=lease.view)
        assert f.ok,(seed,f.reason)
        result.append(dict(seed=seed,rounds=rounds,slot_checks=slots_checked,
                           final_reached=len(f.verification.reached)))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hkb-core",required=True)
    parser.add_argument("--seeds-per-kind",type=int,default=12)
    parser.add_argument("--json",type=Path)
    args=parser.parse_args()
    core=load_core(args.hkb_core);binding=bind_hkb_read(core.read)
    rows=[]
    for ki,kind in enumerate(KINDS):
        for j in range(args.seeds_per_kind):
            seed=39000+ki*100+j
            world,laws,query,p=make_fixture(core,kind,seed)
            expected=oracle_class(core.read(world,laws,SCOPE,query.subject,budget=4096))
            for cap in CAPS+(100000,):
                plain=one_shot(world,laws,query,p,cap,(1,2),"path_trie")
                got=plain["proof_class"]
                rows.append(dict(kind=kind,seed=seed,cap=cap,arm="path_trie",
                                 correct=got==expected,wrong=got[0]!="unresolved" and got!=expected,
                                 work=plain["work"],status=plain["proof_status"],
                                 issue=0,extension=0,final=plain["verification_work"],rounds=0))
                for leased in (False,True):
                    for split in ((1,4),(1,3)):
                        got,work,status,iw,ew,fw,rounds=recurrent_final(
                            world,laws,query,p,cap,split,binding,leased)
                        if cap==100000:
                            assert got==expected,(kind,seed,leased,got,expected,status)
                        rows.append(dict(kind=kind,seed=seed,cap=cap,
                                         arm=("lease" if leased else "reverify")+f"_{split[0]}/{split[1]}",
                                         correct=got==expected,wrong=got[0]!="unresolved" and got!=expected,
                                         work=work,status=status,issue=iw,extension=ew,final=fw,rounds=rounds))
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["kind"],r["cap"],r["arm"]].append(r)
        grouped["ALL",r["cap"],r["arm"]].append(r)
    summaries=[]
    for (kind,cap,arm),values in sorted(grouped.items()):
        summaries.append(dict(kind=kind,cap=cap,arm=arm,attempts=len(values),
                              correct_definitive=sum(r["correct"] for r in values),
                              wrong_definitive=sum(r["wrong"] for r in values),
                              median_work=median(r["work"] for r in values),
                              median_issue=median(r["issue"] for r in values),
                              median_extension=median(r["extension"] for r in values),
                              median_final=median(r["final"] for r in values),
                              median_rounds=median(r["rounds"] for r in values),
                              statuses=dict(Counter(r["status"] for r in values))))
    random_panel=randomized_relaxation_panel(core,binding)
    result={"scope":"actual exact HKB Map, synthetic fresh declared-law and random cycle cases, detached",
            "hkb_core_sha256":PINNED_CORE_SHA256,"fixtures":len(KINDS)*args.seeds_per_kind,
            "attempts":len(rows),"wrong_definitive":sum(r["wrong"] for r in rows),
            "random_relaxation_fixtures":len(random_panel),
            "random_rounds":sum(r["rounds"] for r in random_panel),
            "random_slot_checks":sum(r["slot_checks"] for r in random_panel),
            "random_panel":random_panel,"summary":summaries,
            "limits":"Both recurrent arms start with minimal head extraction and same HKB typing; ordinary reverify validates prior before each extension, lease independently validates initial view and maintains same trusted immutable owner identity+query token. Both require independent final current validation, same fixed final reserve 1/4 or1/3 of actual remaining budget. Lease charges index setup, local reachability and final distance parity. Path-trie comparison uses usual independent current-slot proof admission. No physical cost claim."}
    if args.json:
        args.json.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ("summary","random_panel")}|
                     {"all":[x for x in summaries if x["kind"]=="ALL"]},indent=2))


if __name__=="__main__":
    main()
