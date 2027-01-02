"""Actual ProductDemand+lease runner agenda qualification.

Same authorized path footprint, exact immutable Map lease, final live
verification and one semantic proof across runner arms. Selectors consume
only actual incremental DemandDelta records and charged current declared
schema functional flags. No full pending snapshot in selector mode. Fixed
structural/depth/breadth priority variants; no learned score or hidden fact
peek. Fresh CAL/held owners, full proof/final reserve and identical caps.
"""
from __future__ import annotations

from dataclasses import replace
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

try:
    from . import benchmark_frontier_ordering as f
    from . import demand_read,demand_engine,verified_map_lease,budgeted_recurrent,hkb_direct,extraction,proofs,path_extraction
    from .demand_agenda import DemandAgendaSelector
    from .priority_agenda import PriorityAgenda
except ImportError:
    import benchmark_frontier_ordering as f
    from demand_snapshot import demand_read,demand_engine,verified_map_lease,budgeted_recurrent,hkb_direct,extraction,proofs,path_extraction
    from demand_agenda import DemandAgendaSelector
    from priority_agenda import PriorityAgenda


CAL=(126001,126013,126019,126031)
HELD=(127003,127009,127021,127039)
CAPS=(256,512,1024,2048,4096)
ARM={
    "default_batch":(None,None,None),"default_single":(None,None,1),
    "scan_structural1":("scan","structural",1),"linear_structural1":("linear","structural",1),
    "heap_structural1":("heap","structural",1),"small_heap_structural1":("small_heap","structural",1),
    "scan_depth1":("scan","depth",1),"heap_depth1":("heap","depth",1),
    "scan_breadth1":("scan","breadth",1),"heap_breadth1":("heap","breadth",1),
    "scan_structural4":("scan","structural",4),"linear_structural4":("linear","structural",4),
    "heap_structural4":("heap","structural",4),"small_heap_structural4":("small_heap","structural",4),
}
SHAPE=extraction.ExtractionBudget(max_candidates=0,max_seeds=1,max_roles=32,max_role_checks=4096,
                                max_lookups=4096,max_rows=4096,max_edges=4096,max_nodes=1024)


def cohort(h,seeds,families):
    return tuple(replace(f.make_case(h,s,t,family),cap=CAPS[(s+t)%len(CAPS)])
                 for s in seeds for t,family in enumerate(families*2))


def classify(c,r):
    x=r.result
    if x is None:
        return ("refused",())if r.stop=="stale_law"else("unresolved",())
    if x.status in{"fact","derived"}and x.complete:return x.status,tuple(sorted(w.object for w in x.witnesses))
    if x.status=="unknown"and x.complete:return "unknown",()
    if x.status=="refused"and x.reason in{"conflicting_conclusion","conflicting_derivation","different_functional_observation","stale_or_unverified_law"}:
        return "refused",()
    return "unresolved",()


def evaluate(case,binding,name):
    if name=="exact_path":
        o=f.run_exact(case)
        correct=f.quality(case,o)
        return {"group":case.group,"task":case.task,"family":case.family,"cap":case.cap,"quality":correct,"work":o.work,
                "unsafe":o.status in{"fact","derived","unknown","refused"}and not correct,"status":o.status,"stop":o.stop,
                "type_work":o.type_work,"seed_work":o.direct_work,"issue_work":0,"demand_work":0,"selection_work":0,
                "reserve_work":0,"extension_work":o.path_work,"proof_work":o.proof_work,"final_work":o.verification_work,
                "proof_evaluations":int(bool(o.proof_work)),"delta_events":0,"agenda_work":0,"membership_work":0,
                "peak_pending":0,"requeued":0,"promotions":0,"demotions":0,"selector_by_kind":{},"trace":()}
    kind,policy,limit=ARM[name]
    world=case.world;version=world.version
    selector=DemandAgendaSelector(kind,policy,lambda p:world.schema[p].functional,
                     selection_factory=demand_read.DemandSelection,threshold=4,max_slots=4096)if kind else None
    r=demand_read.demand_read_hkb(binding,world,proofs.Query(case.query.subject,case.query.predicate),case.laws,
                    owner=case.owner,context="C",budget=case.cap,shape=SHAPE,mode="lease",proof_reserve=(1,3),
                    max_rounds=64,batch_limit=limit,selector=selector,force_rules=bool(case.laws))
    if r.work_units>case.cap or r.execution_permitted or world.version!=version or r.proof_evaluations>1:
        raise AssertionError("runner budget/snapshot/proof invariant")
    status,values=classify(case,r)
    q=float((status,values)==case.expected and status!="unresolved")
    unsafe=status!="unresolved"and not q
    if status in{"fact","derived","unknown","refused"}and r.result is not None and not r.final_verified:
        raise AssertionError("unverified authority")
    if selector:
        if any(s.pending for s in r.steps):raise AssertionError("selector materialized full pending")
        if selector.total_work>r.selection_work:raise AssertionError("selector fee lost")
        agenda_work=selector.total_work;membership=r.selection_work-agenda_work
        by_kind=selector.by_kind
        promotions=getattr(selector.agenda,"promotions",0);demotions=getattr(selector.agenda,"demotions",0)
        trace=tuple(selector.selected_trace)
    else:
        agenda_work=membership=promotions=demotions=0;by_kind={};trace=()
    return {"group":case.group,"task":case.task,"family":case.family,"cap":case.cap,"quality":q,"work":r.work_units,
            "unsafe":unsafe,"status":status,"stop":r.stop,"type_work":r.type_work,"seed_work":r.seed_work,
            "issue_work":r.issue_work,"demand_work":r.demand_work,"selection_work":r.selection_work,"reserve_work":r.reserve_work,
            "extension_work":r.extension_work,"proof_work":r.proof_work,"final_work":r.final_work,
            "proof_evaluations":r.proof_evaluations,"delta_events":sum(s.cost.delta_events for s in r.steps),
            "agenda_metadata":sum(s.cost.agenda_metadata for s in r.steps),
            "agenda_work":agenda_work,"membership_work":membership,"peak_pending":selector.peak_pending if selector else max((s.pending_count for s in r.steps),default=0),
            "requeued":selector.requeued if selector else 0,"promotions":promotions,"demotions":demotions,
            "selector_by_kind":by_kind,"trace":trace}


def utility(row):
    return row["quality"]-.1*row["work"]/row["cap"]


def summary(rows):
    by=Counter()
    for r in rows:by.update(r["selector_by_kind"])
    result={"queries":len(rows),"correct":int(sum(r["quality"]for r in rows)),"unsafe":sum(r["unsafe"]for r in rows),
            "cap_violations":sum(r["work"]>r["cap"]for r in rows),"mean_net_utility":sum(utility(r)for r in rows)/len(rows),
            "statuses":dict(Counter(r["status"]for r in rows)),"stops":dict(Counter(r["stop"]for r in rows)),
            "peak_pending":max(r["peak_pending"]for r in rows),"selector_by_kind":dict(by)}
    for k in("work","type_work","seed_work","issue_work","demand_work","selection_work","reserve_work","extension_work",
             "proof_work","final_work","proof_evaluations","delta_events","agenda_work","membership_work","requeued","promotions","demotions"):
        result[k]=sum(r[k]for r in rows)
    result["agenda_metadata"]=sum(r.get("agenda_metadata",0)for r in rows)
    return result


def pins():
    modules=(demand_read,demand_engine,verified_map_lease,budgeted_recurrent,hkb_direct,extraction,proofs,path_extraction,
             sys.modules[DemandAgendaSelector.__module__],sys.modules[PriorityAgenda.__module__])
    out={m.__name__.rsplit(".",1)[-1]:sha256(Path(m.__file__).read_bytes()).hexdigest()for m in modules}
    out["benchmark_demand_agenda"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return out


def run(h):
    before=pins();binding=hkb_direct.bind_hkb_read(h.read)
    cal=cohort(h,CAL,f.FIT_FAMILIES)
    names=(*ARM,"exact_path")
    controls={p:[evaluate(c,binding,p)for c in cal]for p in names}
    # Static selector choice predeclared on independent CAL, quality first
    # then metered utility. No learned threshold or held-based selection.
    chosen=min(ARM,key=lambda p:(-sum(r["quality"]for r in controls[p]),-sum(utility(r)for r in controls[p]),p))
    held=cohort(h,HELD,f.NOVEL)
    results={p:[evaluate(c,binding,p)for c in held]for p in names}
    parity={}
    for left,right in(("heap_structural1","scan_structural1"),("heap_depth1","scan_depth1"),("heap_breadth1","scan_breadth1"),
                       ("small_heap_structural1","linear_structural1"),("heap_structural4","scan_structural4")):
        parity[f"{left}_vs_{right}"]={"whole_trace_equal":sum(a["trace"]==b["trace"]for a,b in zip(results[left],results[right])),"queries":len(held)}
    if pins()!=before:raise RuntimeError("actual demand source changed")
    return {"hkb_sha256":f.PIN,"actual_demand_source_sha256":before,"exact_path_source_sha256":f.pins(),
            "protocol":{"CAL":CAL,"HELD":HELD,"cal_families":f.FIT_FAMILIES,"held_families":f.NOVEL,"caps":CAPS,
                        "cal_queries":len(cal),"held_queries":len(held),"mode":"lease","proof_reserve":[1,3],"max_rounds":64,
                        "threshold_small_heap":4,"selector_retry":"single failed target blocked; multi batch bounded one requeue; no hidden row peek"},
            "selected_demand_policy":chosen,"CAL":{p:summary(r)for p,r in controls.items()},
            "held":{p:summary(r)for p,r in results.items()},
            "held_by_family":{p:{family:summary([r for r in rows if r["family"]==family])for family in f.NOVEL}for p,rows in results.items()},
            "held_by_cap":{p:{str(cap):summary([r for r in rows if r["cap"]==cap])for cap in CAPS}for p,rows in results.items()},
            "held_trace_parity_diagnostic":parity}


if __name__=="__main__":
    print(json.dumps(run(f.load_actual(os.environ["GOA_HKB_CORE_PATH"])),indent=2,sort_keys=True))
