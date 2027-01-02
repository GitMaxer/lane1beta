"""Fresh exact no-cache linear path vs general trie under same logical caps."""
import argparse
from collections import defaultdict, Counter
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

from .benchmark_extraction import load_core,PINNED_CORE_SHA256
from .benchmark_path_extraction import (BASE,CAPS,KINDS,LIMITS,OWNER,SCOPE,
                                        make_fixture,oracle_class,proof_class)
from .extraction import verify_current_view
from .path_extraction import extract_path_view
from .linear_path_extraction import linear_applicable,extract_linear_view
from .path_plan_verify import verify_path_plan
from .proofs import Rule,reason


def run(world,laws,query,p,cap,extractor):
    type_work=2+sum(2+len(law.path)+(2 if law.guard else 0) for law in laws)
    left=cap-type_work
    rules=tuple(Rule.from_hkb(world,l,query.subject) for l in laws)
    out=extractor(world,p,replace(BASE,max_work_units=left//2),owner=OWNER,limits=LIMITS)
    v=verify_current_view(world,out.view,replace(BASE,max_work_units=left-out.work_units),
                          owner=OWNER)
    total=type_work+out.work_units+v.work_units
    if not v.ok:
        return ("unresolved",()),total
    r=reason(out.view,query,rules,current_owner=OWNER,current_generation=world.version,
             current_scope_version=world.scope_versions[SCOPE],
             current_law_versions=world.scope_versions,budget=cap-total,
             force_rules=True,shared_prefix=True)
    total+=r.work
    assert total<=cap
    return proof_class(r),total


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hkb-core",required=True)
    parser.add_argument("--seeds-per-kind",type=int,default=12)
    parser.add_argument("--json",type=Path)
    args=parser.parse_args()
    core=load_core(args.hkb_core)
    rows=[];full=[];ineligible=[]
    for ki,kind in enumerate(KINDS):
        for j in range(args.seeds_per_kind):
            seed=37000+100*ki+j
            world,laws,query,p=make_fixture(core,kind,seed)
            if not linear_applicable(p):
                ineligible.append({"kind":kind,"seed":seed})
                continue
            t=extract_path_view(world,p,BASE,owner=OWNER,limits=LIMITS)
            l=extract_linear_view(world,p,BASE,owner=OWNER,limits=LIMITS)
            assert t.complete and l.complete
            assert (t.view.edges,t.view.slots)==(l.view.edges,l.view.slots)
            assert t.work_units-l.work_units==t.plan_cost.trie_steps+t.plan_cost.cache_checks
            assert verify_path_plan(world,p,l,BASE,owner=OWNER,
                                    expected_plan_digest=p.digest,expected_laws=laws,limits=LIMITS).ok
            full.append(dict(kind=kind,seed=seed,trie_work=t.work_units,linear_work=l.work_units,
                             saved=t.work_units-l.work_units,lookups=l.view.cost.lookups,
                             trie_steps=t.plan_cost.trie_steps,cache_checks=t.plan_cost.cache_checks))
            expected=oracle_class(core.read(world,laws,SCOPE,query.subject,budget=4096))
            for cap in CAPS+(100000,):
                for name,extractor in (("general_trie",extract_path_view),("linear",extract_linear_view)):
                    got,work=run(world,laws,query,p,cap,extractor)
                    correct=got==expected
                    wrong=got[0]!="unresolved" and not correct
                    if cap==100000:
                        assert correct
                    rows.append(dict(kind=kind,seed=seed,cap=cap,arm=name,
                                     correct=correct,wrong=wrong,work=work))
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["kind"],r["cap"],r["arm"]].append(r)
        grouped["ALL",r["cap"],r["arm"]].append(r)
    summaries=[]
    for (kind,cap,arm),values in sorted(grouped.items()):
        summaries.append(dict(kind=kind,cap=cap,arm=arm,attempts=len(values),
                              correct_definitive=sum(r["correct"] for r in values),
                              wrong_definitive=sum(r["wrong"] for r in values),
                              median_work=median(r["work"] for r in values)))
    out={"scope":"actual pinned HKB Map, synthetic fresh declared-law cases, detached",
         "hkb_core_sha256":PINNED_CORE_SHA256,"eligible":len(full),"ineligible":len(ineligible),
         "ineligible_kinds":dict(Counter(r["kind"] for r in ineligible)),
         "unrestricted_exact_slot_parity":len(full),"attempts":len(rows),
         "wrong_definitive":sum(r["wrong"] for r in rows),
         "median_trie_extraction_work":median(r["trie_work"] for r in full),
         "median_linear_extraction_work":median(r["linear_work"] for r in full),
         "median_saved_work":median(r["saved"] for r in full),
         "summary":summaries,"per_fixture":full,
         "limits":"Only one distinct-predicate body plus nonoverlapping guard/head is eligible. Multiple paths/repeated roles use general trie. Same proof/verification, same fixed 1/2 extraction reserve under total logical budget. Actual direct HKB read may be cheaper for semantic-only queries; linear is a graph-view projection optimization."}
    if args.json:
        args.json.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in out.items() if k not in ("summary","per_fixture")}|
                     {"all":[x for x in summaries if x["kind"]=="ALL"]},indent=2))


if __name__=="__main__":
    main()
