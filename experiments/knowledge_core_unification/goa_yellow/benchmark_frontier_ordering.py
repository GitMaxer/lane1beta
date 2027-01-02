"""Actual HKB frontier/slot ordering with downstream proof feedback.

Offline counterfactual next-slot rollouts replay a predeclared structural
prefix on the same immutable owner. One alternate admitted slot + actual
selection fee, then structural continuation. The target is independently
scored final HKB answer and full work, not nodes/visits or unseen truth.
FIT/CAL/GATE/HELD owners and novel task families are disjoint. Existing root
exact path_read (linear/trie + independent closure verifier) is strong static.
"""
from __future__ import annotations

from dataclasses import dataclass,asdict
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import json
import os
import sys

try:
    from . import extraction,proofs,path_extraction,path_plan_verify,path_read,pipeline_pooled
    from .benchmark_pipeline import load_actual,PIN
    from .adaptive_routing import Mode,PolicyTrial,admit_against_baselines
    from .frontier_ordering import extract_ordered_view,SlotTable,Pair,calibrate
except ImportError:
    from frontier_snapshot import extraction,proofs,path_extraction,path_plan_verify,path_read,pipeline_pooled
    from frontier_snapshot.benchmark_pipeline import load_actual,PIN
    from frontier_snapshot.adaptive_routing import Mode,PolicyTrial,admit_against_baselines
    from frontier_ordering import extract_ordered_view,SlotTable,Pair,calibrate


FIT=(121001,121013,121019,121031)
CAL=(122003,122017,122021,122039)
GATE=(122101,122113,122129,122131)
HELD=(123001,123011,123023,123037)
FIT_FAMILIES=("direct","fork_conflict","short_long","guard_body","branch_reconverge","late_missing","multi_value_fanout","duplicate_receipts","typed_sparse")
NOVEL=("direct_flood","sibling_conflict_late","guard_conflict_mix","wide_reconvergence","shared_prefix_laws","long_short_compete","source_replica","heterogeneous_fanout","repeated_role_cycles")
CAPS=(128,256,512,1024,2048)
STATIC=("structural","depth","breadth","random","exact_path")
LEARNED=("mean_slot","safe_slot")


@dataclass(frozen=True)
class Case:
    group:str
    task:int
    family:str
    owner:str
    world:object
    query:object
    laws:tuple
    expected:tuple[str,tuple[str,...]]
    cap:int


def make_case(h,seed,task,family):
    rng=Random(seed*6_000_053+task)
    owner=f"frontier-owner-{seed}-{task}"
    entities={};roles={};facts=[];laws=[]
    def add(a,p,b,*,domain="N",target="N",functional=True,source=None,scope="C"):
        for name,typ in((a,domain),(b,target)):
            if entities.setdefault(name,typ)!=typ:raise ValueError("fixture type collision")
        sig=(domain,target,functional)
        if roles.setdefault(p,sig)!=sig:raise ValueError("fixture schema collision")
        facts.append(h.Fact(f"e{len(facts):05d}",scope,a,p,b,source or f"s{rng.randrange(12)}"))
    def role(p,domain="N",target="N",functional=True):roles.setdefault(p,(domain,target,functional))
    if family in {"typed_sparse","heterogeneous_fanout"}:
        depth=rng.randint(2,4);wide=family=="heterogeneous_fanout"
        role("h","T0",f"T{depth}",not wide)
        entities["root"]="T0"
        for i in range(depth):role(f"r{i}",f"T{i}",f"T{i+1}",not(wide and i==0))
        for j in range(rng.randint(5,9)if wide else 1):
            a="root"
            for i in range(depth):
                b=f"endpoint{j}"if i==depth-1 else f"branch{j}_{i}"
                add(a,f"r{i}",b,domain=f"T{i}",target=f"T{i+1}",functional=not(wide and i==0));a=b
        laws=[h.Law("L",tuple(f"r{i}"for i in range(depth)),"h")]
    else:
        multi=family in{"multi_value_fanout","branch_reconverge","wide_reconvergence","shared_prefix_laws","short_long"}
        role("h",functional=not multi)
        for a in("root","goal","wrong","yes","no","side","a","b","c","u","v"):entities[a]="N"
        add("side","noise","side")
        if family in{"direct","direct_flood"}:
            for j in range(1 if family=="direct"else rng.randint(4,8)):add("root","h","goal",source=f"direct{j}")
        elif family in{"fork_conflict","sibling_conflict_late","multi_value_fanout","branch_reconverge","wide_reconvergence","late_missing"}:
            width=rng.randint(4,8)if family!="wide_reconvergence"else rng.randint(8,12)
            conflict_at=rng.randrange(width)
            for i in range(width):
                node=f"branch{i}";add("root","p",node,functional=False)
                if family=="late_missing"and i%3:continue
                endpoint="join"if family in{"branch_reconverge","wide_reconvergence"}else f"next{i}"
                add(node,"q",endpoint)
                if family=="fork_conflict"and i==conflict_at:add(node,"q",f"contrary{i}",source="contrary")
                if family in{"branch_reconverge","wide_reconvergence"}:continue
                add(endpoint,"r","goal"if family!="multi_value_fanout"else f"goal{i}")
                if family=="sibling_conflict_late"and i==conflict_at:add(endpoint,"r","wrong",source="contrary")
            role("r")
            if family in{"branch_reconverge","wide_reconvergence"}:add("join","r","goal")
            laws=[h.Law("L",("p","q","r"),"h")]
        elif family in{"short_long","long_short_compete","shared_prefix_laws"}:
            add("root","p","a");add("a","q","goal")
            add("a","r","b");add("b","s","goal"if family!="short_long"else"wrong")
            laws=[h.Law("short",("p","q"),"h"),h.Law("long",("p","r","s"),"h")]
            if family=="long_short_compete":
                add("a","q","wrong",source="contrary")
            if family=="shared_prefix_laws":
                add("b","x","u");laws.append(h.Law("shared",("p","r","x"),"h"))
                add("root","g","yes");laws.append(h.Law("guarded",("p","q"),"h",("g","yes")))
        elif family in{"guard_body","guard_conflict_mix"}:
            # One long unguarded body, one short guarded body; guards may be
            # active, inactive, missing or conflicting. Actual source reads
            # must determine activation, not fixture labels.
            if task%4!=3:add("root","g","yes"if task%2 else"no")
            else:role("g")
            if family=="guard_conflict_mix"and task%2:add("root","g","no",source="contrary")
            add("root","p","a");add("a","q","b");add("b","r","goal")
            add("root","v","u");add("u","x","goal")
            laws=[h.Law("long",("p","q","r"),"h"),h.Law("guarded",("v","x"),"h",("g","yes"))]
            if family=="guard_conflict_mix":
                add("root","g2","yes"if task%3 else"no")
                laws.append(h.Law("other",("p","q","r"),"h",("g2","yes")))
        elif family in{"duplicate_receipts","source_replica"}:
            for i,(a,p,b)in enumerate((("root","p","a"),("a","q","b"),("b","r","goal"))):
                for j in range(rng.randint(2,5)):add(a,p,b,source=f"corroborating_{i}_{j}")
            add("a","x","u");add("u","s","goal")
            laws=[h.Law("main",("p","q","r"),"h"),h.Law("other",("p","x","s"),"h")]
        elif family=="repeated_role_cycles":
            add("root","repeat","a");add("a","repeat","b");add("b","repeat","a")
            laws=[h.Law("L",("repeat",)*rng.randint(3,4),"h")]
        else:raise ValueError(family)
    for j in range(rng.randint(5,20)):
        add(f"external{j}","external",f"external{j+1}",domain="Z",target="Z",scope="OTHER")
    world=h.Map(entities,tuple(h.Role(p,*sig)for p,sig in roles.items()),tuple(facts))
    if laws and task%3==0:
        laws=[h.Law(l.key,l.path,l.head,l.guard,l.sources,(("C",world.scope_versions["C"]),))for l in laws]
    query=proofs.Query("root","h")
    if laws:
        truth=h.read(world,tuple(laws),"C","root",budget=8192)
        expected=("derived",tuple(truth.values))if truth.status in{"supported","inferred","dependent_match"}else(
            ("unknown",())if truth.status=="unknown"else("refused",()))
    else:
        expected=("fact",tuple(sorted({f.obj for f in world.lookup("C","root","h")})))
    return Case(f"frontier-seed-{seed}",task,family,owner,world,query,tuple(laws),expected,CAPS[(seed+task)%len(CAPS)])


def cohort(h,seeds,families,repeats=3):
    return tuple(make_case(h,s,t,f)for s in seeds for t,f in enumerate(families*repeats))


@dataclass(frozen=True)
class Outcome:
    status:str
    values:tuple[str,...]
    work:int
    type_work:int
    direct_work:int
    path_work:int
    verification_work:int
    proof_work:int
    selection_work:int
    feature_work:int
    trace:tuple
    forced_applied:bool
    switches:int
    stop:str
    valid_hypothesis:bool
    expected_hypothesis:bool


def classify(case,result,stop):
    if result is None:
        return ("refused",(),False,False)if stop=="stale_law"else("unresolved",(),False,False)
    if result.status in{"fact","derived"}and result.complete:return result.status,tuple(sorted(w.object for w in result.witnesses)),False,False
    if result.status=="unknown"and result.complete:return "unknown",(),False,False
    if result.status=="refused"and result.reason in{"conflicting_conclusion","conflicting_derivation","different_functional_observation","stale_or_unverified_law"}:
        return "refused",(),False,False
    if result.status=="hypothesis":
        # Explicit hypothetical path witnesses only; independent current
        # slot verification has already qualified their supplied observations.
        valid=bool(result.witnesses)
        expected=case.expected[0]=="derived"and any(w.object in case.expected[1]for w in result.witnesses)
        return "hypothesis",(),valid,expected
    return "unresolved",(),False,False


def run_exact(case):
    r=path_read.read_path(case.world,owner=case.owner,context="C",query=case.query,laws=case.laws,budget=case.cap,
                         direct_cap=90,audit_laws=bool(case.laws),independent_plan=True,prefer_linear=True)
    typ,vals,hyp,eh=classify(case,r.result,r.stop)
    if r.execution_permitted or r.work_units>case.cap:raise AssertionError("path authority/cap")
    return Outcome(typ,vals,r.work_units,r.type_work,r.direct_work,r.path_work,r.verification_work,r.proof_work,0,0,(),False,0,r.stop,hyp,eh)


def run_ordered(case,policy,table=None,robust=False,forced_prefix=(),forced_fee_index=None):
    world=case.world;version=world.version
    tw=dw=pw=vw=rw=sw=fw=0;planned=None;trace=();forced=False;switches=0
    def finish(stop,result=None):
        typ,vals,hyp,eh=classify(case,result,stop)
        total=tw+dw+pw+vw+rw
        if total>case.cap or world.version!=version:raise AssertionError("pooled/snapshot invariant")
        return Outcome(typ,vals,total,tw,dw,pw,vw,rw,sw,fw,trace,forced,switches,stop,hyp,eh)
    required=2+int(case.query.object is not None)
    if case.cap<required:return finish("type_budget")
    tw=required
    cap=min(90,case.cap-tw)
    direct=None
    if cap>=9:
        direct,_=pipeline_pooled.pooled_stage(world,case.owner,"C",case.query,(),Mode.FAST,cap,False)
        dw=direct.measured
        if direct.result and direct.result.status=="refused":return finish("direct_refused",direct.result)
        if direct.result and direct.result.status=="fact"and not case.laws:return finish("direct_fact",direct.result)
    if not case.laws:return finish("no_declared_law",direct.result if direct else None)
    remaining=case.cap-tw-dw
    rules=[];specs=[]
    for law in case.laws:
        need=2+len(law.path)+(2 if law.guard else 0)+len(law.fit_versions)
        if need>remaining:return finish("law_type_budget")
        remaining-=need;tw+=need
        if any(world.scope_versions.get(key)!=pin for key,pin in law.fit_versions):return finish("stale_law")
        rules.append(proofs.Rule.from_hkb(world,law,case.query.subject));specs.append(path_extraction.PathSpec.from_hkb(law))
    if remaining<1:return finish("policy_budget")
    tw+=1;remaining-=1
    plan=path_extraction.PathPlan(case.owner,version,"C",case.query.subject,case.query.predicate,tuple(specs),world.scope_versions.get("C",""))
    exp=remaining//2
    mode="learned"if policy in LEARNED else policy
    out=extract_ordered_view(world,plan,path_read._budget(exp),owner=case.owner,policy=mode,table=table,robust=robust,
              random_seed=int(case.group.rsplit("-",1)[-1])*101+case.task,forced_prefix=forced_prefix,forced_fee_index=forced_fee_index,
              limits=path_extraction.PlanLimits(),early_conflict=True)
    planned=out.planned;pw=out.work_units;sw=out.selection_work;fw=out.feature_work
    trace=out.trace;forced=out.forced_applied;switches=sum(t.chosen!=t.structural for t in trace)if policy in LEARNED else 0
    if pw>exp:raise AssertionError("path work cap")
    verified=path_plan_verify.verify_path_plan(world,plan,planned,path_read._budget(remaining-pw),owner=case.owner,
                    expected_plan_digest=plan.digest,expected_laws=case.laws)
    vw=verified.work_units
    if not verified.ok:return finish("view_refused:"+verified.reason)
    result=proofs.reason(planned.view,case.query,tuple(rules),current_owner=case.owner,current_generation=version,
              current_scope_version=world.scope_versions.get("C",""),current_law_versions=world.scope_versions,
              budget=remaining-pw-vw,force_rules=True,shared_prefix=True)
    rw=result.work
    if result.status in{"fact","derived"}and(not planned.complete or not result.complete or not verified.independently_closed):
        return finish("plan_incomplete")
    return finish(result.status,result)


def quality(c,o):
    return float((o.status,o.values)==c.expected and o.status in{"fact","derived","unknown","refused"})


def utility(c,o):
    return quality(c,o)-.1*o.work/c.cap


def feedback(cases):
    rows=[];base_calls=rollouts=applied=actual_work=branch_states=omitted=0
    for c in cases:
        base=run_ordered(c,"structural");base_calls+=1;actual_work+=base.work
        prefix=[];visited=0
        for trace in base.trace:
            if len(trace.candidates)>1:
                branch_states+=1
                if visited<3:
                    base_candidate=trace.candidates[0]
                    alternatives=trace.candidates[1:4]
                    omitted+=max(0,len(trace.candidates)-1-len(alternatives))
                    for candidate in alternatives:
                        forced=run_ordered(c,"structural",forced_prefix=tuple(prefix)+(candidate.key,),forced_fee_index=len(prefix))
                        rollouts+=1;actual_work+=forced.work;applied+=forced.forced_applied
                        # Prefix replay must be exact for all executed earlier
                        # decisions. A budget cutoff at intervention remains
                        # a negative attempted label, not a removed sample.
                        actual=tuple(t.chosen for t in forced.trace[:len(prefix)])
                        if actual!=tuple(prefix):raise AssertionError("counterfactual baseline prefix changed")
                        rows.append(Pair(c.group,candidate,base_candidate,quality(c,forced)-quality(c,base),utility(c,forced)-utility(c,base)))
                    visited+=1
                else:omitted+=len(trace.candidates)-1
            prefix.append(trace.chosen)
    return tuple(rows),{"base_queries":base_calls,"actual_rollouts":rollouts,"forced_applied":applied,
                        "branch_states":branch_states,"predeclared_omitted_alternatives":omitted,
                        "actual_work":actual_work,"pair_rows":len(rows)}


def evaluate(c,policy,table=None,robust=False):
    if policy=="exact_path":o=run_exact(c)
    elif policy in LEARNED and(table is None or not table.active(robust)):
        o=run_ordered(c,"structural")
    else:o=run_ordered(c,policy,table,robust)
    q=quality(c,o);unsafe=o.status in{"fact","derived","unknown","refused"}and not q
    return {"group":c.group,"task":str(c.task),"family":c.family,"cap":c.cap,"quality":q,"work":o.work,
            "unsafe":unsafe,"status":o.status,"expected":c.expected[0],"type_work":o.type_work,"direct_work":o.direct_work,
            "path_work":o.path_work,"verification_work":o.verification_work,"proof_work":o.proof_work,
            "selection_work":o.selection_work,"feature_work":o.feature_work,"switches":o.switches,"stop":o.stop,
            "hypothesis":o.valid_hypothesis,"expected_hypothesis":o.expected_hypothesis,"decisions":len(o.trace)}


def summary(rows):
    return {"queries":len(rows),"correct":int(sum(r["quality"]for r in rows)),"unsafe":sum(r["unsafe"]for r in rows),
            "work":sum(r["work"]for r in rows),"cap_violations":sum(r["work"]>r["cap"]for r in rows),
            "mean_net_utility":sum(r["quality"]-.1*r["work"]/r["cap"]for r in rows)/len(rows),
            "hypothesis_witness":sum(r["hypothesis"]for r in rows),"expected_endpoint_hypothesis":sum(r["expected_hypothesis"]for r in rows),
            "type_work":sum(r["type_work"]for r in rows),"direct_work":sum(r["direct_work"]for r in rows),
            "path_work":sum(r["path_work"]for r in rows),"verification_work":sum(r["verification_work"]for r in rows),
            "proof_work":sum(r["proof_work"]for r in rows),"selection_work":sum(r["selection_work"]for r in rows),
            "feature_work":sum(r["feature_work"]for r in rows),"switches":sum(r["switches"]for r in rows),
            "decisions":sum(r["decisions"]for r in rows),"statuses":dict(Counter(r["status"]for r in rows)),
            "stops":dict(Counter(r["stop"]for r in rows))}


def trials(rows):
    return [PolicyTrial(r["group"],r["task"],r["cap"],r["work"],r["quality"],r["unsafe"])for r in rows]


def pins():
    modules=(extraction,proofs,path_extraction,path_plan_verify,path_read,pipeline_pooled,sys.modules[SlotTable.__module__],sys.modules[PolicyTrial.__module__],sys.modules[path_read.extract_linear_view.__module__])
    out={m.__name__.rsplit(".",1)[-1]:sha256(Path(m.__file__).read_bytes()).hexdigest()for m in modules}
    out["benchmark_frontier_ordering"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return out


def run(h):
    before=pins()
    fit,cal,gate=(cohort(h,seeds,FIT_FAMILIES)for seeds in(FIT,CAL,GATE))
    fr,fm=feedback(fit);cr,cm=feedback(cal)
    if {r.group for r in fr}&{r.group for r in cr}:raise AssertionError("FIT/CAL overlap")
    table=SlotTable.fit(fr,min_rows=6,min_groups=3,min_gain=.005)
    allowed=calibrate(table,cr);safe=table.filtered(allowed)
    gr={p:[evaluate(c,p,table if p=="mean_slot"else safe if p=="safe_slot"else None,p=="safe_slot")for c in gate]for p in(*STATIC,*LEARNED)}
    admission={p:admit_against_baselines(trials(gr[p]),{b:trials(gr[b])for b in STATIC},
                   cost_penalty=.1,min_net_gain=.005,group_noninferiority=True)for p in LEARNED}
    passed=[p for p,a in admission.items()if a.admitted]
    chosen=max(passed,key=lambda p:(admission[p].candidate_utility,p))if passed else admission["mean_slot"].fallback
    # Gate complete before novel topology owners are constructed.
    held=cohort(h,HELD,NOVEL)
    hr={p:[evaluate(c,p,table if p=="mean_slot"else safe if p=="safe_slot"else None,p=="safe_slot")for c in held]for p in(*STATIC,*LEARNED)}
    if pins()!=before:raise RuntimeError("actual source changed")
    return {"hkb_sha256":PIN,"actual_source_sha256":before,
            "protocol":{"FIT":FIT,"residual_CAL":CAL,"GATE":GATE,"HELD":HELD,"fit_families":FIT_FAMILIES,"held_families":NOVEL,
                        "caps":CAPS,"fit_queries":len(fit),"cal_queries":len(cal),"gate_queries":len(gate),"held_queries":len(held),
                        "max_branch_states_per_query":3,"max_alternatives_per_state":3,"slot_selection_fee":"charged candidate scans/sort + up to3 relative 2-level lookups",
                        "quality":"exact upstream HKB answer/semantic refusal; hypothesis witness separately; no node/visit labels"},
            "FIT":fm,"residual_CAL":cm,"supported_pairs":table.supported,"positive_mean_pairs":table.positive_mean,
            "positive_safe_pairs":table.positive_safe,"CAL_safe_keys":len(allowed),"offline_mean_active":table.active(False),"offline_safe_active":safe.active(True),
            "gate":{p:asdict(a)for p,a in admission.items()},"selected":chosen,
            "gate_controls":{p:summary(r)for p,r in gr.items()},"held_diagnostic":{p:summary(r)for p,r in hr.items()},
            "held_by_family":{p:{f:summary([r for r in rows if r["family"]==f])for f in NOVEL}for p,rows in hr.items()},
            "held_by_cap":{p:{str(cap):summary([r for r in rows if r["cap"]==cap])for cap in CAPS}for p,rows in hr.items()},
            "static_gate_ceiling":int(sum(max(gr[p][i]["quality"]for p in STATIC)for i in range(len(gate)))),
            "static_held_ceiling":int(sum(max(hr[p][i]["quality"]for p in STATIC)for i in range(len(held))))}


if __name__=="__main__":
    print(json.dumps(run(load_actual(os.environ["GOA_HKB_CORE_PATH"])),indent=2,sort_keys=True))
