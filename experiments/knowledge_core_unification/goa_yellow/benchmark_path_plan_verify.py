"""Fresh actual-Map qualification of independent path-plan completeness."""
import argparse
from collections import defaultdict, Counter
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

from .benchmark_extraction import load_core, PINNED_CORE_SHA256
from .benchmark_path_extraction import (BASE, CAPS, KINDS, LIMITS, OWNER, SCOPE,
                                        make_fixture, oracle_class, one_shot,
                                        proof_class)
from .extraction import verify_current_view
from .path_extraction import extract_path_view
from .path_plan_verify import verify_path_plan
from .proofs import Rule, reason


def qualified(world,laws,query,p,cap,split):
    tw=2+sum(2+len(law.path)+(2 if law.guard else 0) for law in laws)
    if cap<tw:
        return ("unresolved",()),0,"type_budget",0
    rules=tuple(Rule.from_hkb(world,l,query.subject) for l in laws)
    available=cap-tw
    eb=replace(BASE,max_work_units=available*split[0]//split[1])
    out=extract_path_view(world,p,eb,owner=OWNER,limits=LIMITS)
    v=verify_path_plan(world,p,out,replace(BASE,max_work_units=available-out.work_units),
                       owner=OWNER,expected_plan_digest=p.digest,
                       expected_receipt=out.receipt,expected_laws=laws,limits=LIMITS)
    spent=tw+out.work_units+v.work_units
    assert spent<=cap
    if not v.ok or not v.independently_closed or not out.complete:
        return ("unresolved",()),spent,v.reason,v.work_units
    r=reason(out.view,query,rules,current_owner=OWNER,current_generation=world.version,
             current_scope_version=world.scope_versions[SCOPE],
             current_law_versions=world.scope_versions,budget=cap-spent,
             force_rules=True,shared_prefix=True)
    total=spent+r.work
    assert total<=cap
    return proof_class(r),total,r.status,v.work_units


def hostile_panel(world,laws,p,out):
    base=replace(BASE,max_work_units=100000)
    verified=verify_path_plan(world,p,out,base,owner=OWNER,
                              expected_plan_digest=p.digest,expected_laws=laws,
                              expected_receipt=out.receipt,limits=LIMITS)
    assert verified.ok and verified.independently_closed
    local=verify_current_view(world,out.view,base,owner=OWNER)
    assert local.ok
    # Deliberately omit a current head closure. Existing local-view validator
    # may permit its absence because GraphView.complete is False; the plan
    # verifier must reject the forged complete claim independently of hash.
    head=(p.subject,p.head)
    hslot=next(s for s in out.view.slots if (s.subject,s.predicate)==head)
    removed=set(hslot.edge_ids)
    badview=replace(out.view,edges=tuple(e for e in out.view.edges if e.id not in removed),
                    slots=tuple(s for s in out.view.slots if (s.subject,s.predicate)!=head))
    badout=replace(out,view=badview,conflict_slots=tuple(k for k in out.conflict_slots if k!=head))
    local_bad=verify_current_view(world,badview,base,owner=OWNER)
    v=verify_path_plan(world,p,badout,base,owner=OWNER,expected_plan_digest=p.digest,
                       expected_laws=laws,limits=LIMITS)
    assert not v.ok
    # Try a leaf branch omission preserving local closure/reachability.
    leaf_trials=leaf_local_pass=leaf_plan_reject=0
    for s in out.view.slots:
        key=s.subject,s.predicate
        if key==head or s.status!="observed":
            continue
        leaf_trials+=1
        removed=set(s.edge_ids)
        bv=replace(out.view,edges=tuple(e for e in out.view.edges if e.id not in removed),
                   slots=tuple(x for x in out.view.slots if (x.subject,x.predicate)!=key))
        if not verify_current_view(world,bv,base,owner=OWNER).ok:
            continue
        leaf_local_pass+=1
        vo=verify_path_plan(world,p,replace(out,view=bv),base,owner=OWNER,
                            expected_plan_digest=p.digest,expected_laws=laws,limits=LIMITS)
        assert not vo.ok
        leaf_plan_reject+=1
    # A new extraction self-consistent with a different declaration cannot
    # replace the authorized plan digest.
    changed=replace(p,paths=p.paths[:-1])
    forged=extract_path_view(world,changed,base,owner=OWNER,limits=LIMITS)
    reject=verify_path_plan(world,changed,forged,base,owner=OWNER,
                            expected_plan_digest=p.digest,limits=LIMITS)
    assert not reject.ok and reject.reason=="unauthorized_plan_declaration"
    stale=replace(p,paths=(replace(p.paths[0],fit_versions=((SCOPE,"stale"),)),)+p.paths[1:])
    wrong=extract_path_view(world,stale,base,owner=OWNER,limits=LIMITS)
    reject=verify_path_plan(world,stale,wrong,base,owner=OWNER,
                            expected_plan_digest=stale.digest,limits=LIMITS)
    assert not reject.ok and reject.reason=="stale_law_pin"
    return {"ordinary_verification_work":local.work_units,
            "qualified_verification_work":verified.work_units,
            "head_omission_local_pass":int(local_bad.ok),"head_omission_rejected":1,
            "leaf_trials":leaf_trials,"leaf_local_pass":leaf_local_pass,
            "leaf_plan_rejected":leaf_plan_reject,
            "forged_declaration_rejected":1,"stale_law_rejected":1}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hkb-core",required=True)
    parser.add_argument("--seeds-per-kind",type=int,default=12)
    parser.add_argument("--json",type=Path)
    args=parser.parse_args()
    core=load_core(args.hkb_core)
    rows=[]
    attacks=[]
    for ki,kind in enumerate(KINDS):
        for j in range(args.seeds_per_kind):
            seed=33000+ki*100+j  # disjoint from initial path benchmark
            world,laws,query,p=make_fixture(core,kind,seed)
            expected=oracle_class(core.read(world,laws,SCOPE,query.subject,budget=4096))
            before=world.dump()
            out=extract_path_view(world,p,BASE,owner=OWNER,limits=LIMITS)
            assert out.complete
            attacks.append(dict(kind=kind,seed=seed,**hostile_panel(world,laws,p,out)))
            for cap in CAPS+(100000,):
                plain=one_shot(world,laws,query,p,cap,(1,2),"path_trie")
                got=plain["proof_class"]
                rows.append(dict(kind=kind,seed=seed,cap=cap,arm="ordinary",
                                 correct=got==expected,wrong=got[0]!="unresolved" and got!=expected,
                                 work=plain["work"],verification_work=plain["verification_work"],
                                 status=plain["proof_status"]))
                for split in ((1,4),(1,3),(1,2)):
                    got,work,status,vw=qualified(world,laws,query,p,cap,split)
                    rows.append(dict(kind=kind,seed=seed,cap=cap,arm=f"qualified_{split[0]}/{split[1]}",
                                     correct=got==expected,wrong=got[0]!="unresolved" and got!=expected,
                                     work=work,verification_work=vw,status=status))
                    if cap==100000:
                        assert got==expected,(kind,seed,got,expected,status)
            assert world.dump()==before
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["kind"],r["cap"],r["arm"]].append(r)
        grouped["ALL",r["cap"],r["arm"]].append(r)
    summary=[]
    for (kind,cap,arm),values in sorted(grouped.items()):
        summary.append({"kind":kind,"cap":cap,"arm":arm,"attempts":len(values),
                        "correct_definitive":sum(r["correct"] for r in values),
                        "wrong_definitive":sum(r["wrong"] for r in values),
                        "median_work":median(r["work"] for r in values),
                        "median_verification_work":median(r["verification_work"] for r in values),
                        "statuses":dict(Counter(r["status"] for r in values))})
    totals={k:sum(r[k] for r in attacks) for k in
            ("head_omission_local_pass","head_omission_rejected","leaf_trials",
             "leaf_local_pass","leaf_plan_rejected","forged_declaration_rejected",
             "stale_law_rejected")}
    result={"scope":"fresh synthetic typed maps using exact HKB Map and direct read oracle, detached",
            "hkb_core_sha256":PINNED_CORE_SHA256,"fixtures":len(attacks),
            "attempts":len(rows),"wrong_definitive":sum(r["wrong"] for r in rows),
            "median_ordinary_verification_work":median(r["ordinary_verification_work"] for r in attacks),
            "median_qualified_verification_work":median(r["qualified_verification_work"] for r in attacks),
            "attacks":totals,"per_fixture":attacks,"summary":summary,
            "notes":"Qualified arm replaces ordinary current-slot verification with combined independently authorized plan and exact current-slot verification. Fixed extraction splits 1/4,1/3,1/2. Only independently closed plan receipts may reach proof. Actual logical work, not physical energy."}
    if args.json:
        args.json.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ("per_fixture","summary")}|
                     {"all":[x for x in summary if x["kind"]=="ALL"]},indent=2))


if __name__=="__main__":
    main()
