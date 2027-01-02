"""Fresh costly guard/branching/irrelevant contradiction control panel."""
import argparse
from collections import Counter,defaultdict
from dataclasses import replace
import json
from pathlib import Path
import random
from statistics import median

from .benchmark_extraction import load_core,PINNED_CORE_SHA256
from .benchmark_path_extraction import BASE,OWNER,SCOPE,oracle_class,proof_class
from .benchmark_interleaved_demand import mixed_fixture
from .benchmark_budgeted_recurrent import path_control
from .hkb_direct import bind_hkb_read
from .demand_read import DemandSelection,demand_read_hkb
from .path_extraction import PathPlan,PathSpec,extract_path_view
from .proofs import Query,Rule,reason
from .extraction import GraphRequest,extract_view,verify_current_view
from .conflict_refusal import (find_conflict_witness,verify_conflict_witness,
                               admit_current_conflict,ConflictRefusal)

KINDS=("expensive_guard_body_conflict","branch_conflict","guard_conflict_early",
       "irrelevant_conflict","inactive_guard_conflict","late_guarded_conflict",
       "guard_body_shared")
CAPS=(128,256,512,1024,2048,4096,100000)


class BodyFirst:
    """Observable phase-only static selector, no conflict/reward knowledge."""
    def __init__(self):
        self.items={};self.selected=()
    def __call__(self,engine,step,cap,batch):
        work=0
        for d in engine.drain_pending_deltas():
            if work>=cap:return DemandSelection((),work,"agenda_budget")
            work+=1
            if d.kind=="remove":self.items.pop(d.key,None)
            else:self.items[d.key]=d
        for key in self.selected:
            if work>=cap:return DemandSelection((),work,"agenda_budget")
            work+=1
            d=engine.pending_priority(key)
            if d is not None:self.items[key]=d
        self.selected=()
        out=[]
        while self.items and len(out)<batch:
            # One metered observable comparison per pending entry; no hidden
            # conflict labels, no global graph, no priority heap required.
            if work+len(self.items)>cap:break
            work+=len(self.items)
            def priority(d):
                phase={"head":0,"body":1,"guards":2}.get(d.phase,3)
                return phase,d.min_remaining_hops,-d.waiting_count,d.key
            chosen=min(self.items.values(),key=priority)
            self.items.pop(chosen.key);out.append(chosen.key)
        self.selected=tuple(out)
        return DemandSelection(tuple(out),work,"selected" if out else "agenda_budget")


def fixture(core,kind,seed):
    if kind in ("expensive_guard_body_conflict","guard_conflict_early","guard_body_shared"):
        w,ls,q,p=mixed_fixture(core,kind,seed)
        return w,ls,q,p,None
    rng=random.Random(seed)
    entities={f"n{i}":"N" for i in range(24)}
    roles=(core.Role("r","N","N",kind!="branch_conflict"),core.Role("s","N","N"),
           core.Role("t","N","N"),core.Role("g","N","N"),
           core.Role("g2","N","N"),core.Role("noise","N","N"),core.Role("h","N","N",False))
    rows={}
    target=None
    if kind=="branch_conflict":
        rows["n0","r"]=("n1","n2","n3")
        rows["n1","s"]=("n4",);rows["n2","s"]=("n5","n6");rows["n3","s"]=("n7",)
        rows["n4","t"]=("n8",);rows["n7","t"]=("n9",)
        rows["n0","g"]=("n10",)*(15+rng.randrange(24))
        rows["n0","g2"]=("n11",)*(8+rng.randrange(15))
        specs=[(("r","s","t"),None),(("r","t"),("g","n10")),(("r","s"),("g2","n11"))]
    elif kind=="irrelevant_conflict":
        rows["n0","r"]=("n1",);rows["n1","s"]=("n2",);rows["n2","t"]=("n3",)
        rows["n0","noise"]=("n4",);rows["n4","s"]=("n5","n6")
        rows["n0","g"]=("n7",)
        specs=[(("r","s","t"),None),(("noise","s"),("g","n8"))]
        target=("n4","s")
    elif kind=="inactive_guard_conflict":
        rows["n0","r"]=("n1",);rows["n1","s"]=("n2","n3")
        rows["n0","g"]=("n7",)
        specs=[(("r","s"),("g","n8"))]
        target=("n1","s")
    else:
        rows["n0","r"]=("n1",);rows["n1","s"]=("n2","n3")
        rows["n0","t"]=("n4",)
        rows["n0","g"]=("n7",)*(12+rng.randrange(24))
        specs=[(("t",),None),(("r","s"),("g","n7"))]
    facts=[]
    for (sub,pred),targets in sorted(rows.items()):
        for j,target_obj in enumerate(targets):
            facts.append(core.Fact(f"e{len(facts):04}",SCOPE,sub,pred,target_obj,f"src{j}"))
    w=core.Map(entities,roles,tuple(facts))
    ls=tuple(core.Law(f"L{i}",chain,"h",guard,
                      fit_versions=((SCOPE,w.scope_versions[SCOPE]),))
             for i,(chain,guard) in enumerate(specs))
    q=Query("n0","h")
    p=PathPlan(OWNER,w.version,SCOPE,q.subject,q.predicate,
               tuple(PathSpec.from_hkb(l) for l in ls),w.scope_versions[SCOPE])
    return w,ls,q,p,target


def path_minimal(world,laws,q,p,cap,split):
    tw=2+sum(2+len(l.path)+(2 if l.guard else 0)+len(l.fit_versions) for l in laws)
    left=cap-tw
    rules=tuple(Rule.from_hkb(world,l,q.subject) for l in laws)
    out=extract_path_view(world,p,replace(BASE,max_work_units=left*split[0]//split[1]),
                          owner=OWNER,limits=BASE_LIMITS)
    v=verify_current_view(world,out.view,replace(BASE,max_work_units=left-out.work_units),
                          owner=OWNER)
    spent=tw+out.work_units+v.work_units
    if not v.ok:return ("unresolved",()),spent,False,False
    if out.conflict_slots:
        c=find_conflict_witness(out.view,p,out.conflict_slots[0],cap-spent,
                                expected_plan_digest=p.digest)
        spent+=c.work
        if c.witness is None:return ("unresolved",()),spent,True,False
        return ("refused",()),spent,True,True
    r=reason(out.view,q,rules,current_owner=OWNER,current_generation=world.version,
             current_scope_version=world.scope_versions[SCOPE],
             current_law_versions=world.scope_versions,budget=cap-spent,
             force_rules=True,shared_prefix=True)
    return proof_class(r),spent+r.work,True,False


from .path_extraction import PlanLimits
BASE_LIMITS=PlanLimits(max_states=4096)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hkb-core",required=True)
    parser.add_argument("--seeds-per-kind",type=int,default=12)
    parser.add_argument("--json",type=Path)
    args=parser.parse_args()
    core=load_core(args.hkb_core);binding=bind_hkb_read(core.read)
    rows=[];fixtures=0;irrelevant_rejected=0;tamper_rejected=0
    for ki,kind in enumerate(KINDS):
        for j in range(args.seeds_per_kind):
            seed=59000+ki*100+j;fixtures+=1
            world,laws,q,p,irrelevant=fixture(core,kind,seed)
            expected=oracle_class(core.read(world,laws,SCOPE,q.subject,budget=4096))
            if irrelevant is not None:
                # Broad actual graph has the unrelated conflict, but the
                # authorized active law prefix does not reach/activate it.
                roles=tuple(r.name for r in world.roles)
                req=GraphRequest(OWNER,world.version,SCOPE,roles,3,subjects=(q.subject,))
                v=extract_view(world,req,BASE,owner=OWNER)
                assert any((s.subject,s.predicate)==irrelevant and s.status=="conflict" for s in v.slots)
                a=admit_current_conflict(binding,world,laws,p,v,irrelevant,BASE,owner=OWNER,
                                         expected_plan_digest=p.digest)
                assert a.refusal is None
                irrelevant_rejected+=1
            for cap in CAPS:
                for guard,selector,minimal in (
                        ("interleaved","body_first",False),("interleaved","body_first",True),
                        ("interleaved","batch",False),("interleaved","batch",True),
                        ("wait_all","body_first",True),("wait_all","batch",False),
                        ("wait_all","batch",True)):
                    r=demand_read_hkb(binding,world,q,laws,owner=OWNER,context=SCOPE,budget=cap,
                                      shape=BASE,mode="lease",guard_mode=guard,
                                      proof_reserve=(1,3),minimal_conflict=minimal,
                                      selector=BodyFirst() if selector=="body_first" else None,
                                      batch_limit=1 if selector=="body_first" else None,max_rounds=64)
                    got=proof_class(r.result)
                    ok=got==expected;wrong=got[0]!="unresolved" and not ok
                    if cap==100000 and not ok:
                        raise AssertionError((kind,seed,guard,selector,minimal,r.stop,got,expected))
                    if cap==100000 and minimal and isinstance(r.result,ConflictRefusal):
                        w=r.result.witness
                        assert verify_conflict_witness(r.view,p,w,100000,expected_plan_digest=p.digest)[0]
                        bad=replace(w,conflict_receipts=w.conflict_receipts[:1])
                        assert not verify_conflict_witness(r.view,p,bad,100000,
                                                           expected_plan_digest=p.digest)[0]
                        tamper_rejected+=1
                    arm=f"{guard}_{selector}_{'minimal' if minimal else 'full'}"
                    rows.append(dict(kind=kind,seed=seed,cap=cap,arm=arm,correct=ok,wrong=wrong,
                                     work=r.work_units,final_verified=r.final_verified,
                                     minimal_return=isinstance(r.result,ConflictRefusal),stop=r.stop))
                for split in ((1,3),(1,2)):
                    got,work,verified,minimal=path_minimal(world,laws,q,p,cap,split)
                    ok=got==expected;wrong=got[0]!="unresolved" and not ok
                    if cap==100000 and not ok:
                        raise AssertionError((kind,seed,"path_minimal",got,expected))
                    rows.append(dict(kind=kind,seed=seed,cap=cap,arm=f"path_minimal_{split[0]}/{split[1]}",
                                     correct=ok,wrong=wrong,work=work,final_verified=verified,
                                     minimal_return=minimal,stop=got[0]))
                    full=path_control(world,laws,q,p,cap,split,False)
                    got,work,stop,verified=full
                    ok=got==expected;wrong=got[0]!="unresolved" and not ok
                    rows.append(dict(kind=kind,seed=seed,cap=cap,arm=f"path_full_{split[0]}/{split[1]}",
                                     correct=ok,wrong=wrong,work=work,final_verified=verified,
                                     minimal_return=False,stop=stop))
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["kind"],r["cap"],r["arm"]].append(r)
        grouped["ALL",r["cap"],r["arm"]].append(r)
    summaries=[]
    for (kind,cap,arm),values in sorted(grouped.items()):
        summaries.append(dict(kind=kind,cap=cap,arm=arm,attempts=len(values),
                              correct_definitive=sum(r["correct"] for r in values),
                              wrong_definitive=sum(r["wrong"] for r in values),
                              final_verified=sum(r["final_verified"] for r in values),
                              minimal_returns=sum(r["minimal_return"] for r in values),
                              median_work=median(r["work"] for r in values),
                              stops=dict(Counter(r["stop"] for r in values))))
    out={"scope":"actual exact HKB Map, synthetic fresh conflict/guard cases, detached",
         "hkb_core_sha256":PINNED_CORE_SHA256,"fixtures":fixtures,"attempts":len(rows),
         "wrong_definitive":sum(r["wrong"] for r in rows),
         "irrelevant_conflicts_rejected":irrelevant_rejected,"tampered_conflict_receipts_rejected":tamper_rejected,
         "summary":summaries,
         "limits":"Minimal result is conditional/local refusal witness, not full proof or global HKB status. Actual current admitted slots independently verified; owner/law pins and authorized active guard/directed prefix required. Body-first observable phase/remaining-hop/consumer agenda is metered, no hidden conflict labels. Same total caps, compare same selector full vs minimal and direct path full/minimal. No positive shortcut, no source independence/native authority."}
    if args.json:args.json.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in out.items() if k!="summary"}|
                     {"all":[x for x in summaries if x["kind"]=="ALL"]},indent=2))


if __name__=="__main__":
    main()
