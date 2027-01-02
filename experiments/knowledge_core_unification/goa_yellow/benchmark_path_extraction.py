"""Path-trie vs domain-dispatched BFS vs targeted recurrent typed extraction.

All mechanisms use the exact same current HKB Ultimate Map, declared laws,
logical total budget and independent oracle. Detached algorithmic qualification
only (no native spikes, chemistry or physical energy claim).
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import random
from statistics import median

from .benchmark_extraction import load_core, PINNED_CORE_SHA256
from .extraction import (ExtractionBudget, GraphRequest, extract_view,
                         verify_current_view)
from .path_extraction import PathPlan, PathSpec, PlanLimits, extract_path_view
from .proofs import Query, Rule, reason, reason_recurrently_hkb

KINDS = ("heterogeneous", "homogeneous", "branching", "repeated_role",
         "shared_prefix", "body_conflict", "missing", "guard_inactive",
         "guard_conflict", "head_conflict")
CAPS = (128, 256, 512, 1024, 2048)
SPLITS = ((1,4),(1,3),(1,2))
OWNER = "bench-owner"
SCOPE = "ctx"
BASE = ExtractionBudget(max_candidates=0,max_seeds=1,max_roles=32,
                        max_role_checks=4096,max_lookups=4096,max_rows=4096,
                        max_edges=4096,max_nodes=1024)
LIMITS = PlanLimits(max_states=4096)


def make_fixture(core, kind, seed):
    rng = random.Random(seed)
    roles = []
    rows = {}
    if kind == "heterogeneous":
        entities = {f"n{i}_{j}":f"T{i}" for i in range(5) for j in range(12)}
        roles = [core.Role(f"r{i}",f"T{i}",f"T{i+1}") for i in range(4)]
        roles.append(core.Role("h","T0","T4"))
        subject = "n0_0"
        chain = tuple(f"r{i}" for i in range(4))
        for i, pred in enumerate(chain):
            for j in range(12):
                rows[f"n{i}_{j}",pred] = (f"n{i+1}_{rng.randrange(12)}",)
            rows[f"n{i}_0",pred] = (f"n{i+1}_0",)
        lawspec = [(chain,None)]
    else:
        n = 36+rng.randrange(12)
        entities = {f"n{i}":"N" for i in range(n)}
        subject = "n0"
        bodyroles = ("r",) if kind=="repeated_role" else ("r0","r1","r2","r3")
        for pred in bodyroles:
            functional = not (kind=="branching" and pred in ("r0","r1"))
            roles.append(core.Role(pred,"N","N",functional))
            for j in range(n):
                count=1 if functional else 2+rng.randrange(2)
                rows[f"n{j}",pred] = tuple(f"n{k}" for k in rng.sample(range(n),count))
        head_functional = kind not in ("branching","shared_prefix")
        roles.append(core.Role("h","N","N",head_functional))
        if kind == "repeated_role":
            chain=("r",)*4
            for i in range(4):
                rows[f"n{i}","r"]=(f"n{i+1}",)
            lawspec=[(chain,None)]
        elif kind == "branching":
            # Actual nonfunctional branches; HKB head intentionally nonfunctional.
            lawspec=[(("r0","r1","r2"),None)]
        elif kind == "shared_prefix":
            rows["n0","r0"]=("n1",)
            rows["n1","r1"]=("n2",)
            rows["n2","r2"]=("n3",)
            rows["n2","r3"]=("n4",)
            lawspec=[(("r0","r1","r2"),None),(("r0","r1","r3"),None)]
        else:
            chain=("r0","r1","r2","r3")
            for i,pred in enumerate(chain):
                rows[f"n{i}",pred]=(f"n{i+1}",)
            guard=None
            if kind=="body_conflict":
                rows["n2","r2"]=("n3","n5")
            if kind=="missing":
                del rows["n2","r2"]
            if kind in ("guard_inactive","guard_conflict"):
                roles.append(core.Role("g","N","N"))
                rows["n0","g"]=("n7",) if kind=="guard_inactive" else ("n6","n7")
                guard=("g","n6")
            if kind=="head_conflict":
                rows["n0","h"]=("n4","n5")
            lawspec=[(chain,guard)]
    facts=[]
    for (sub,pred),targets in sorted(rows.items()):
        for target in targets:
            facts.append(core.Fact(f"e{len(facts):04}",SCOPE,sub,pred,target,
                                   f"src{rng.randrange(8)}"))
    # Same entities and roles in another scope; never leak into current proof.
    for source in facts[:min(8,len(facts))]:
        facts.append(core.Fact(f"e{len(facts):04}","other",source.subject,source.role,
                               source.obj,"other-source"))
    world=core.Map(entities,tuple(roles),tuple(facts))
    laws=tuple(core.Law(f"L{i}",chain,"h",guard,
                        fit_versions=((SCOPE,world.scope_versions[SCOPE]),))
               for i,(chain,guard) in enumerate(lawspec))
    query=Query(subject,"h")
    p=PathPlan(OWNER,world.version,SCOPE,subject,"h",
               tuple(PathSpec.from_hkb(law) for law in laws),world.scope_versions[SCOPE])
    return world,laws,query,p


def oracle_class(answer):
    if answer.status in ("supported","dependent_match","inferred"):
        return "positive",tuple(sorted(answer.values))
    if answer.status=="unknown":
        return "unknown",()
    return "refused",()


def proof_class(result):
    if result is None:
        return "unresolved",()
    if result.status in ("fact","derived") and result.complete:
        return "positive",tuple(sorted(w.object for w in result.witnesses))
    if result.status=="unknown" and result.complete:
        return "unknown",()
    if result.status=="refused" and result.reason in (
            "conflicting_conclusion","conflicting_derivation","different_functional_observation"):
        return "refused",()
    return "unresolved",()


def _metered_result(result,work,cap,view,extraction_work,verification_work,stop):
    if not 0<=work<=cap:
        raise AssertionError("pooled work budget overspent")
    return {"proof_class":proof_class(result),
            "proof_status":result.status if result is not None else "not_run",
            "proof_reason":result.reason if result is not None else stop,
            "work":work,"extraction_work":extraction_work,
            "verification_work":verification_work,
            "edges":len(view.edges) if view is not None else 0,
            "slots":len(view.slots) if view is not None else 0}


def one_shot(world,laws,query,p,cap,split,mode):
    # Same declared native HKB type-check cost as recurrent adapter.
    type_work=2+sum(2+len(law.path)+(2 if law.guard else 0) for law in laws)
    if type_work>cap:
        return _metered_result(None,0,cap,None,0,0,"type_check_budget")
    rules=tuple(Rule.from_hkb(world,law,query.subject) for law in laws)
    remaining=cap-type_work
    extraction_cap=remaining*split[0]//split[1]
    eb=replace(BASE,max_work_units=extraction_cap)
    if mode=="path_trie":
        plan_result=extract_path_view(world,p,eb,owner=OWNER,limits=LIMITS)
        view,ew=plan_result.view,plan_result.work_units
    else:
        request=GraphRequest(OWNER,world.version,SCOPE,p.roles,
                             max(len(law.path) for law in laws),subjects=(query.subject,),
                             expected_scope_version=world.scope_versions[SCOPE],
                             domain_dispatch=True)
        view=extract_view(world,request,eb,owner=OWNER)
        ew=view.cost.work_units
    assert ew<=extraction_cap
    verification=verify_current_view(world,view,replace(BASE,max_work_units=remaining-ew),
                                     owner=OWNER)
    vw=verification.work_units
    if not verification.ok:
        return _metered_result(None,type_work+ew+vw,cap,view,ew,vw,
                               "view_"+verification.reason)
    proof=reason(view,query,rules,current_owner=OWNER,current_generation=world.version,
                 current_scope_version=world.scope_versions[SCOPE],
                 current_law_versions=world.scope_versions,budget=remaining-ew-vw,
                 force_rules=True,shared_prefix=True)
    return _metered_result(proof,type_work+ew+vw+proof.work,cap,view,ew,vw,"")


def recurrent(world,laws,query,p,cap):
    # Strong head-only initial extraction, then targeted exact remaining slots
    # from the real HKB adapter. Declaring allowed roles adds no evidence.
    request=GraphRequest(OWNER,world.version,SCOPE,(p.head,),1,
                         subjects=(query.subject,),expected_scope_version=world.scope_versions[SCOPE],
                         domain_dispatch=False)
    direct=extract_view(world,request,replace(BASE,max_work_units=cap),owner=OWNER)
    ew=direct.cost.work_units
    direct=replace(direct,roles=p.roles,complete=False,reason="head_only_seed")
    r=reason_recurrently_hkb(world,direct,query,laws,owner=OWNER,
                             verification_budget=BASE,extension_budget=BASE,
                             budget=cap-ew,max_rounds=8,force_rules=True,
                             shared_prefix=True)
    proof=r.reason.final if r.reason is not None else None
    vw=r.initial_verification_work+sum(x.verification_work for x in r.extensions)
    return _metered_result(proof,ew+r.work,cap,r.view,
                           ew+sum(x.extraction_work for x in r.extensions),vw,r.stop)


def extraction_only(world,p,cap):
    budget=replace(BASE,max_work_units=cap)
    path=extract_path_view(world,p,budget,owner=OWNER,limits=LIMITS)
    request=GraphRequest(OWNER,world.version,SCOPE,p.roles,
                         max(len(x.chain) for x in p.paths),subjects=(p.subject,),
                         expected_scope_version=world.scope_versions[SCOPE])
    bfs=extract_view(world,request,budget,owner=OWNER)
    assert path.work_units<=cap and bfs.cost.work_units<=cap
    assert verify_current_view(world,path.view,BASE,owner=OWNER).ok
    assert verify_current_view(world,bfs,BASE,owner=OWNER).ok
    return path,bfs


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row["kind"],row["cap"],row["arm"]].append(row)
        groups["ALL",row["cap"],row["arm"]].append(row)
    result=[]
    for (kind,cap,arm),values in sorted(groups.items()):
        result.append({"kind":kind,"cap":cap,"arm":arm,"attempts":len(values),
                       "correct_definitive":sum(x["correct"] for x in values),
                       "wrong_definitive":sum(x["wrong"] for x in values),
                       "unresolved":sum(not x["correct"] and not x["wrong"] for x in values),
                       "median_work":median(x["work"] for x in values),
                       "median_extraction_work":median(x["extraction_work"] for x in values),
                       "median_verification_work":median(x["verification_work"] for x in values),
                       "median_edges":median(x["edges"] for x in values),
                       "statuses":dict(Counter(x["proof_status"] for x in values))})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hkb-core",required=True)
    parser.add_argument("--seeds-per-kind",type=int,default=12)
    parser.add_argument("--json",type=Path)
    args=parser.parse_args()
    if not 1<=args.seeds_per_kind<=100:
        parser.error("bounded seed count 1..100")
    core=load_core(args.hkb_core)
    rows=[]
    oracles=Counter()
    fixture_pins=[]
    extraction_parity=[]
    for ki,kind in enumerate(KINDS):
        for j in range(args.seeds_per_kind):
            seed=31000+ki*100+j
            world,laws,query,p=make_fixture(core,kind,seed)
            expected=oracle_class(core.read(world,laws,SCOPE,query.subject,budget=4096))
            oracles[kind,expected[0]]+=1
            fixture_pins.append({"kind":kind,"seed":seed,"version":world.version,
                                 "oracle_class":expected[0],"oracle_values":len(expected[1])})
            # Independent unrestricted oracle parity for every fixture.
            path,bfs=extraction_only(world,p,100000)
            assert path.complete and bfs.complete
            pkeys={(s.subject,s.predicate):s for s in path.view.slots}
            bkeys={(s.subject,s.predicate):s for s in bfs.slots}
            assert all(bkeys.get(k)==s for k,s in pkeys.items())
            extraction_parity.append({"kind":kind,"seed":seed,
                                      "path_work":path.work_units,"bfs_work":bfs.cost.work_units,
                                      "path_edges":len(path.view.edges),"bfs_edges":len(bfs.edges)})
            for cap in CAPS + (100000,):
                arms=[("path_trie_1/2",one_shot(world,laws,query,p,cap,(1,2),"path_trie"))]
                arms.extend((f"bfs_{a}/{b}",one_shot(world,laws,query,p,cap,(a,b),"bfs"))
                            for a,b in SPLITS)
                arms.append(("targeted_recurrent",recurrent(world,laws,query,p,cap)))
                for arm,result in arms:
                    got=result.pop("proof_class")
                    correct=got==expected
                    wrong=got[0]!="unresolved" and not correct
                    if cap==100000 and not correct:
                        raise AssertionError(("unrestricted oracle mismatch",kind,seed,arm,expected,got,result))
                    rows.append(dict(kind=kind,seed=seed,cap=cap,arm=arm,
                                     correct=correct,wrong=wrong,**result))
    summary=summarize(rows)
    out={"scope":"detached exact pinned HKB Ultimate Map; synthetic independent worlds, not native SNN",
         "hkb_core_sha256":PINNED_CORE_SHA256,
         "caps":CAPS,"unrestricted_cap":100000,"seeds_per_kind":args.seeds_per_kind,
         "fixtures":fixture_pins,
         "oracle_counts":[{"kind":k,"class":c,"n":n} for (k,c),n in sorted(oracles.items())],
         "controls":"Path-trie receives 1/2 actual remainder for extraction. Minimal declared-role, domain-dispatched indexed BFS receives 1/4,1/3 or 1/2; all fixed before outcomes. Targeted recurrence starts head-only, uses actual combined prior+incremental cap. All charge HKB typing, extraction, current verification, proof. Equal total cap, unused work available to verifier/proof; no physical cost claim.",
         "summary":summary,"unrestricted_extraction_subset":extraction_parity,
         "attempts":len(rows),"wrong_definitive":sum(x["wrong"] for x in rows)}
    if args.json:
        args.json.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({"attempts":out["attempts"],"wrong_definitive":out["wrong_definitive"],
                      "all": [r for r in summary if r["kind"]=="ALL"]},indent=2))


if __name__=="__main__":
    main()
