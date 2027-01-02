"""GY03 actual-HKB selective routing across distinct graph/proof operators.

Strong static controls: exact path trie, evidence-gated guard-first, minimal
typed-role pooled BFS, targeted recurrence reusing the common direct view,
and deterministic fallback cascades. Each policy pays the same FAST probe
and its actual bounded decisions, then operates within the same full cap.
Pairwise switch tables are fit from verified answer and metered-work deltas;
CAL approves only sufficiently supported no-regression safe switches.
No held tuning, no new HKB index/geometry/weights or native execution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import json
import os
import sys

try:
    from . import extraction, proofs, pipeline, pipeline_pooled, path_extraction, guard_plan
    from .benchmark_pipeline import load_actual, PIN
    from .adaptive_routing import Mode, PolicyTrial, admit_against_baselines
    from .pairwise_routing import ContextKey, PairFeedback, SwitchTable, calibrate_safe_switches
except ImportError:
    from route_snapshot import extraction, proofs, pipeline, pipeline_pooled, path_extraction, guard_plan
    from route_snapshot.benchmark_pipeline import load_actual, PIN
    from route_snapshot.adaptive_routing import Mode, PolicyTrial, admit_against_baselines
    from pairwise_routing import ContextKey, PairFeedback, SwitchTable, calibrate_safe_switches


FIT=(81001,81013,81017,81031)
CAL=(82003,82013,82021,82031)
GATE=(82103,82109,82129,82139)
HELD=(83003,83017,83033,83047)
FIT_FAMILIES=("direct","homogeneous_chain","typed_chain","guard_inactive_dense","guard_active",
              "branch_multi","shared_prefix","missing","conflict")
NOVEL=("direct_flood","repeat_role_cycle","guard_conflict_dense","dual_guard_mixed","heterogeneous_fanout",
       "scope_noise_stale","law_collision","reconvergence","multi_law_shared","source_replica")
CAPS=(128,256,512,1024,2048)
FAST_CAP=90
MIN_STAGE=9
BASIC=("path","guard","minimal","recurrent")
STATIC=(*BASIC,"path_first","guard_first","minimal_first","recurrent_first","typed")
LEARNED=("mean_switch","safe_switch")
CONFIGS={
    "path":((1,4),(1,3),(1,2),(3,5),(3,4)),
    "minimal":((1,4),(1,3),(1,2),(3,5),(3,4)),
    "guard":((.4,.25),(.6,.25),(.6,.4),(.8,.25)),
    "recurrent":((4,),(8,)),
}
BASE=extraction.ExtractionBudget(max_candidates=0,max_seeds=1,max_roles=32,max_role_checks=4096,
            max_lookups=4096,max_rows=4096,max_edges=4096,max_nodes=1024)
LIMITS=path_extraction.PlanLimits(max_paths=32,max_path_length=8,max_states=4096)


@dataclass(frozen=True)
class Case:
    group:str
    task:int
    family:str
    owner:str
    world:object
    query:object
    laws:tuple
    rules:tuple
    expected:tuple[str,tuple[str,...]]
    budget:int


def make_case(h,seed,task,family):
    rng=Random(seed*9_000_041+task)
    owner=f"distinct-owner-{seed}-{task}"
    entities={}
    specs={}
    facts=[]
    slots={}
    def entity(name,typ="N"):
        old=entities.setdefault(name,typ)
        if old!=typ:raise ValueError("fixture type collision")
        return name
    def role(name,domain="N",target="N",functional=True):
        specs[name]=(domain,target,functional)
    def add(a,p,b,*,scope="C",source=None):
        d,t,_=specs[p];entity(a,d);entity(b,t)
        key=(scope,a,p)
        slots.setdefault(key,[]).append(b)
        facts.append(h.Fact(f"e{len(facts):05d}",scope,a,p,b,source or f"src{rng.randrange(10)}"))
    laws=[]
    if family in {"typed_chain","heterogeneous_fanout"}:
        depth=rng.randint(2,4)
        head_multi=family=="heterogeneous_fanout"
        role("h","T0",f"T{depth}",not head_multi)
        for i in range(depth):role(f"r{i}",f"T{i}",f"T{i+1}",not(head_multi and i==0))
        entity("root","T0");entity("goal",f"T{depth}")
        width=rng.randint(4,9) if head_multi else 1
        for j in range(width):
            a="root"
            for i in range(depth):
                b=f"endpoint{j}" if i==depth-1 else f"branch{j}_{i+1}"
                add(a,f"r{i}",b);a=b
        # Reachable types constrain dispatch. Unrelated other-scope rows do not.
        for i in range(depth):
            for j in range(rng.randint(3,8)):
                add(f"other{i}_{j}",f"r{i}",f"other{i+1}_{j}",scope="OTHER")
        laws=[h.Law("L",tuple(f"r{i}" for i in range(depth)),"h")]
    else:
        multi=family in {"branch_multi","shared_prefix","reconvergence","multi_law_shared"}
        role("h",functional=not multi)
        for p in ("r0","r1","r2","r3","q0","q1","q2","q3"):
            role(p,functional=not(p=="r0" and family in {"branch_multi","reconvergence"}))
        for p in ("v","w"):role(p,functional=False)
        role("x");role("g");role("g2");role("repeat");role("noise")
        entity("root");entity("goal");entity("wrong");entity("yes");entity("no");entity("side")
        add("side","noise","side") # scope exists even on missing direct observations
        if family in {"direct","direct_flood"}:
            for j in range(1 if family=="direct" else rng.randint(4,9)):
                add("root","h","goal",source=f"direct_support{j}")
        elif family=="repeat_role_cycle":
            chain=("repeat",)*rng.randint(3,4)
            names=["root","a","b","a","goal"]
            # Repeated-role finite walk, actual deterministic cycle. The
            # same subject's same role must remain a functional current slot.
            add("root","repeat","a");add("a","repeat","b");add("b","repeat","a")
            laws=[h.Law("L",chain,"h")]
        elif family in {"guard_inactive_dense","guard_conflict_dense","dual_guard_mixed"}:
            add("root","g","yes")
            if family=="guard_conflict_dense":add("root","g","no",source="contrary")
            add("root","r0","a");add("a","r1","b");add("b","r2","goal")
            width=rng.randint(5,14)
            for i in range(width):
                add("root","v",f"n{i}")
                for j in range(rng.randint(2,min(6,width))):
                    add(f"n{i}","w",f"m{(i+j)%width}")
            for i in range(width):add(f"m{i}","x","wrong")
            laws=[h.Law("live",("r0","r1","r2"),"h",("g","yes")),
                  h.Law("inactive",("v","w","x"),"h",("g","no"))]
            if family=="dual_guard_mixed":
                if task%2:add("root","g2","yes")
                # Missing or active secondary guard (same goal), not a hidden
                # family label in the policy feature vector.
                add("root","q0","u");add("u","q1","goal")
                laws.append(h.Law("third",("q0","q1"),"h",("g2","yes")))
        elif family in {"branch_multi","reconvergence"}:
            depth=rng.randint(2,4)
            for j in range(rng.randint(3,9)):
                a="root"
                for i in range(depth):
                    b=("goal" if family=="reconvergence" else f"endpoint{j}") if i==depth-1 else f"branch{j}_{i+1}"
                    add(a,f"r{i}",b);a=b
            laws=[h.Law("L",tuple(f"r{i}" for i in range(depth)),"h")]
        elif family in {"shared_prefix","multi_law_shared"}:
            add("root","r0","a");add("a","r1","b");add("b","r2","goal")
            add("b","r3","wrong");add("b","q0","u")
            laws=[h.Law("L1",("r0","r1","r2"),"h"),h.Law("L2",("r0","r1","r3"),"h")]
            if family=="multi_law_shared":
                laws.append(h.Law("L3",("r0","r1","q0"),"h"))
                add("root","g","yes")
                laws.append(h.Law("L4",("r0","r1","r2"),"h",("g","yes")))
        else:
            depth=rng.randint(2,4)
            chain=tuple(f"r{i}" for i in range(depth))
            spine=("root","a","b","c")[:depth]+("goal",)
            for i,(a,p,b) in enumerate(zip(spine,chain,spine[1:])):
                if family=="missing" and i==depth-1:continue
                add(a,p,b)
                if family=="source_replica":
                    for j in range(rng.randint(1,4)):add(a,p,b,source=f"dup{i}_{j}")
                if family=="conflict" and i==depth-1:add(a,p,"wrong",source="conflict")
            if family=="guard_active":add("root","g","yes")
            laws=[h.Law("L",chain,"h",("g","yes") if family=="guard_active" else None)]
            if family=="law_collision":
                add("root","q0","u");add("u","q1","wrong")
                laws.append(h.Law("L2",("q0","q1"),"h"))
        # Broad homogeneous roles intentionally overlap across node types.
        # Extra role slots may burden BFS but are not automatically legal
        # alternate typed paths. Fill only missing slots, preserve truth.
        if family in {"homogeneous_chain","repeat_role_cycle","shared_prefix","multi_law_shared","source_replica","law_collision"}:
            pool=list(entities)
            for j in range(rng.randint(10,25)):pool.append(entity(f"noise{j}"))
            used=tuple(sorted({p for law in laws for p in law.path}))
            for a in list(pool):
                for p in used:
                    if ("C",a,p) not in slots and rng.random()<.75:
                        add(a,p,rng.choice(pool))
        if family=="scope_noise_stale":
            for j in range(50+rng.randrange(50)):
                add(f"other{j}","noise","side",scope="OTHER")
    world=h.Map(entities,tuple(h.Role(p,*spec) for p,spec in specs.items()),tuple(facts))
    if family=="scope_noise_stale":
        laws=[replace(law,fit_versions=(("C","stale-pin"),)) for law in laws]
    # Some ordinary owners carry exact current law pins; declared count only
    # enters router features, not pin contents or version hashes.
    elif laws and task%3==0:
        laws=[replace(law,fit_versions=(("C",world.scope_versions["C"]),)) for law in laws]
    query=proofs.Query("root","h")
    if laws:
        truth=h.read(world,tuple(laws),"C","root",budget=8192)
        expected=("derived",tuple(truth.values)) if truth.status in {"supported","inferred","dependent_match"} else (
            ("unknown",()) if truth.status=="unknown" else ("refused",()))
    else:
        values=tuple(sorted({f.obj for f in world.lookup("C","root","h")}))
        expected=("fact",values) if values else ("unknown",())
    rules=tuple(proofs.Rule.from_hkb(world,l,query.subject) for l in laws)
    return Case(f"distinct-seed-{seed}",task,family,owner,world,query,tuple(laws),rules,expected,CAPS[(seed+task)%len(CAPS)])


def cohort(h,seeds,families,repeats=3):
    return tuple(make_case(h,s,t,f) for s in seeds for t,f in enumerate(families*repeats))


@dataclass(frozen=True)
class Arm:
    status:str
    values:tuple[str,...]
    work:int
    stop:str
    extraction_work:int=0
    verification_work:int=0

    @property
    def terminal(self):
        return self.status in {"fact","derived","unknown","refused"}


def classify(result):
    if result is None:return "unresolved",()
    if result.status in {"fact","derived"} and result.complete:
        return result.status,tuple(sorted(w.object for w in result.witnesses))
    if result.status=="unknown" and result.complete:return "unknown",()
    if result.status=="refused" and result.reason in {
        "conflicting_conclusion","conflicting_derivation","different_functional_observation","stale_or_unverified_law"}:
        return "refused",()
    return "unresolved",()


def common(case):
    stage,view=pipeline_pooled.pooled_stage(case.world,case.owner,"C",case.query,case.rules,Mode.FAST,min(FAST_CAP,case.budget),audit_rules=bool(case.laws))
    status,vals=classify(stage.result)
    if case.laws and status!="refused":status,vals="unresolved",()
    return stage,view,Arm(status,vals,stage.measured,"common_fast",stage.extraction.work_units,stage.verification.work_units)


def minimal_roles(case):
    roles={case.query.predicate}
    for l in case.laws:
        roles.update(l.path)
        if l.guard:roles.add(l.guard[0])
    return tuple(sorted(roles))


def operate(case,common_view,mode,cap,config):
    if cap<MIN_STAGE:return Arm("unresolved",(),0,"insufficient_stage_budget")
    world=case.world;version=world.version
    roles=minimal_roles(case)
    if mode=="guard":
        cfg=config[mode]
        r=guard_plan.guarded_reason_hkb(world,case.query,case.laws,owner=case.owner,context="C",budget=cap,
            extraction_budget=BASE,verification_budget=BASE,extraction_fraction=cfg[0],guard_fraction=cfg[1])
        final=r.reason.reason.final if r.reason is not None and r.reason.reason is not None else None
        status,vals=classify(final)
        if r.status=="refused_stale_law":status,vals="refused",()
        result=Arm(status,vals,r.work,r.status,
                   r.preflight_extraction_work+r.main_extraction_work,
                   r.preflight_verification_work+(r.reason.initial_verification_work if r.reason else 0))
        if r.execution_permitted:raise AssertionError("guard gave execution permission")
    elif mode in {"path","minimal"}:
        num,den=config[mode]
        ecap=cap*num//den
        eb=replace(BASE,max_work_units=ecap)
        if mode=="path":
            plan=path_extraction.PathPlan(case.owner,version,"C",case.query.subject,case.query.predicate,
                 tuple(path_extraction.PathSpec.from_hkb(l) for l in case.laws),world.scope_versions.get("C",""))
            ex=path_extraction.extract_path_view(world,plan,eb,owner=case.owner,limits=LIMITS)
            view,ew=ex.view,ex.work_units
        else:
            request=extraction.GraphRequest(case.owner,version,"C",roles,max(len(l.path) for l in case.laws),
                       subjects=(case.query.subject,),expected_scope_version=world.scope_versions.get("C",""))
            view=extraction.extract_view(world,request,eb,owner=case.owner);ew=view.cost.work_units
        if ew>ecap:raise AssertionError("extraction cap exceeded")
        r=proofs.reason_recurrently_hkb(world,view,case.query,case.laws,owner=case.owner,
                    verification_budget=BASE,extension_budget=BASE,budget=cap-ew,max_rounds=1,
                    force_rules=True,shared_prefix=True)
        status,vals=classify(r.reason.final if r.reason else None)
        result=Arm(status,vals,ew+r.work,r.stop,ew,r.initial_verification_work)
        if r.execution_permitted:raise AssertionError("proof gave execution permission")
    elif mode=="recurrent":
        ew=0
        if common_view is None:
            request=extraction.GraphRequest(case.owner,version,"C",(case.query.predicate,),1,subjects=(case.query.subject,))
            view=extraction.extract_view(world,request,replace(BASE,max_work_units=cap),owner=case.owner)
            ew=view.cost.work_units
        else:view=common_view
        # Already paid direct extraction; allow exact extension only after
        # wrapper's current-view validation. No copied HKB or new evidence.
        view=replace(view,roles=roles,complete=False,reason="common_verified_head_seed")
        r=proofs.reason_recurrently_hkb(world,view,case.query,case.laws,owner=case.owner,
                    verification_budget=BASE,extension_budget=BASE,budget=cap-ew,max_rounds=config[mode][0],
                    force_rules=True,shared_prefix=True)
        status,vals=classify(r.reason.final if r.reason else None)
        result=Arm(status,vals,ew+r.work,r.stop,ew+sum(x.extraction_work for x in r.extensions),
                     r.initial_verification_work+sum(x.verification_work for x in r.extensions))
        if r.execution_permitted:raise AssertionError("recurrence gave execution permission")
    else:raise ValueError(mode)
    if not 0<=result.work<=cap or world.version!=version:raise AssertionError("operator cap/snapshot violation")
    return result


def metadata_tokens(case):
    return sum(1+len(l.path)+(2 if l.guard else 0)+len(l.fit_versions) for l in case.laws)


def context(case,direct,remaining):
    prefixes=[l.path[:i] for l in case.laws for i in range(1,len(l.path)+1)]
    return ContextKey(len(case.laws),sum(l.guard is not None for l in case.laws),max((len(l.path) for l in case.laws),default=1),
                      len(set(prefixes))<len(prefixes),len(minimal_roles(case)),sum(len(l.fit_versions) for l in case.laws),
                      direct.extraction.rows_inspected,direct.measured,remaining,direct.verification.ok)


def router_fee(case):
    # Precharged logical metadata token dispatch, 4 receipt/feature scalar
    # operations, and maximum 3 table lookups. No scanning FIT examples.
    return metadata_tokens(case)+7


def quality(case,out):
    return float((out.status,out.values)==case.expected and out.terminal)


def static_sequence(case,policy):
    guarded=any(l.guard is not None for l in case.laws)
    if policy in BASIC:return (policy,),0
    if policy=="path_first":return ("path","guard" if guarded else "minimal"),0
    if policy=="guard_first":return ("guard","path") if guarded else ("path","minimal"),0
    if policy=="minimal_first":return ("minimal","path"),0
    if policy=="recurrent_first":return ("recurrent","path"),0
    if policy=="typed":
        # Explicit metadata processing charged to this baseline too.
        shared=len({l.path[:i] for l in case.laws for i in range(1,len(l.path)+1)})<sum(len(l.path) for l in case.laws)
        start="guard" if guarded else "path" if shared or max(len(l.path) for l in case.laws)>2 else "minimal"
        return (start,"path" if start!="path" else "minimal"),metadata_tokens(case)+4
    raise ValueError(policy)


def execute_policy(case,probe,policy,config,extra_fee=0):
    direct,view,last=probe
    charged=last.work
    attempted=[]
    work_by_mode=[]
    selection=0
    if case.laws and not last.terminal:
        sequence,meta_fee=static_sequence(case,policy)
        if charged+extra_fee+meta_fee<case.budget:
            charged+=extra_fee+meta_fee;selection+=extra_fee+meta_fee
            for mode in sequence:
                if case.budget-charged<MIN_STAGE+1:break
                charged+=1;selection+=1 # explicit static dispatch
                out=operate(case,view,mode,case.budget-charged,config)
                charged+=out.work;last=out;attempted.append(mode);work_by_mode.append(out.work)
                if last.terminal:break
    q=quality(case,last)
    unsafe=last.terminal and not q
    return {"group":case.group,"task":str(case.task),"family":case.family,"cap":case.budget,"work":charged,
            "quality":q,"unsafe":unsafe,"status":last.status,"expected":case.expected[0],"direct_work":direct.measured,
            "selection_work":selection,"modes":tuple(attempted),"work_by_mode":tuple(work_by_mode),"stop":last.stop}


def utility(row):
    return row["quality"]-.1*row["work"]/row["cap"]


def choose_configs(cases):
    scores={}
    actual_calls=work=0
    for case in cases:
        probe=common(case);actual_calls+=1;work+=probe[2].work
        if not case.laws or probe[2].terminal:continue
        for mode,options in CONFIGS.items():
            for opt in options:
                row=execute_policy(case,probe,mode,{mode:opt})
                actual_calls+=len(row["modes"]);work+=row["work"]-row["direct_work"]
                rec=scores.setdefault((mode,opt),[0.,0.,0,0])
                rec[0]+=row["quality"];rec[1]+=utility(row);rec[2]+=row["work"];rec[3]+=1
    chosen={mode:max(options,key=lambda o:(scores[(mode,o)][0],scores[(mode,o)][1],-scores[(mode,o)][2],o))
            for mode,options in CONFIGS.items()}
    return chosen,{"actual_calls":actual_calls,"actual_work":work,
                   "scores":{mode:{str(o):scores[(mode,o)] for o in options} for mode,options in CONFIGS.items()}}


def evaluate_static(cases,config):
    return {p:[execute_policy(c,common(c),p,config) for c in cases] for p in STATIC}


def best_static(runs):
    return min(runs,key=lambda p:(-sum(r["quality"] for r in runs[p]),-sum(utility(r)for r in runs[p]),p))


def pair_data(cases,config,anchor):
    rows=[]
    actual_calls=actual_work=0
    for c in cases:
        probe=common(c);actual_calls+=1;actual_work+=probe[2].work
        if not c.laws or probe[2].terminal:continue
        remaining=c.budget-probe[2].work
        fee=router_fee(c)
        if remaining<fee+MIN_STAGE+1:continue
        key=context(c,probe[0],remaining)
        baseline=execute_policy(c,probe,anchor,config)
        actual_calls+=len(baseline["modes"]);actual_work+=baseline["work"]-baseline["direct_work"]
        for p in STATIC:
            if p==anchor:continue
            switched=execute_policy(c,probe,p,config,extra_fee=fee)
            actual_calls+=len(switched["modes"]);actual_work+=switched["work"]-switched["direct_work"]
            rows.append(PairFeedback(c.group,key,p,switched["quality"]-baseline["quality"],utility(switched)-utility(baseline)))
    return tuple(rows),{"pair_rows":len(rows),"actual_stage_calls":actual_calls,"actual_work":actual_work}


def evaluate_learned(case,config,table,robust):
    probe=common(case)
    remaining=case.budget-probe[2].work
    fee=router_fee(case)
    if not case.laws or probe[2].terminal or remaining<fee+MIN_STAGE+1:
        row=execute_policy(case,probe,table.anchor,config)
        return dict(row,chosen=table.anchor,switch_reason="no_routing_needed_or_budget",router_fee=0)
    key=context(case,probe[0],remaining)
    decision=table.choose(key,robust=robust)
    if not 1<=decision.lookups<=3:raise AssertionError("table lookup bound")
    row=execute_policy(case,probe,decision.policy,config,extra_fee=fee)
    return dict(row,chosen=decision.policy,switch_reason=decision.reason,router_fee=fee)


def trials(rows):
    return [PolicyTrial(r["group"],r["task"],r["cap"],r["work"],r["quality"],r["unsafe"]) for r in rows]


def summary(rows):
    n=len(rows)
    return {"queries":n,"correct":int(sum(r["quality"] for r in rows)),"unsafe":sum(r["unsafe"] for r in rows),
            "work":sum(r["work"] for r in rows),"direct_work":sum(r["direct_work"] for r in rows),
            "selection_work":sum(r["selection_work"] for r in rows),"router_fee":sum(r.get("router_fee",0) for r in rows),
            "cap_violations":sum(r["work"]>r["cap"] for r in rows),"mean_net_utility":sum(utility(r)for r in rows)/n,
            "mode_counts":dict(Counter(m for r in rows for m in r["modes"])),
            "stops":dict(Counter(r["stop"]for r in rows)),"statuses":dict(Counter(r["status"]for r in rows)),
            "chosen_counts":dict(Counter(r.get("chosen","") for r in rows if "chosen"in r)),
            "switch_reasons":dict(Counter(r.get("switch_reason","") for r in rows if "switch_reason"in r)),
            "direct_nonfast":sum(r["family"].startswith("direct") and bool(r["modes"]) for r in rows)}


def grid_oracle(runs):
    # Hindsight over actual static policy rows at identical query caps. No
    # training/gate use and no claim of theoretical maximum.
    keys=list(runs)
    n=len(runs[keys[0]])
    return {"queries":n,"correct_ceiling":sum(max(runs[p][i]["quality"] for p in keys)for i in range(n)),
            "minimum_work_on_successes":sum(min(runs[p][i]["work"] for p in keys if runs[p][i]["quality"])
                 for i in range(n)if any(runs[p][i]["quality"] for p in keys))}


def pins():
    modules=(extraction,proofs,pipeline,pipeline_pooled,path_extraction,guard_plan,sys.modules[ContextKey.__module__])
    out={m.__name__.rsplit(".",1)[-1]:sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules}
    out["benchmark_distinct_routing"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return out


def run(h):
    before=pins()
    fit_fs,cal_fs,gate_fs=cohort(h,FIT,FIT_FAMILIES),cohort(h,CAL,FIT_FAMILIES),cohort(h,GATE,FIT_FAMILIES)
    config,config_metrics=choose_configs(fit_fs)
    fit_static=evaluate_static(fit_fs,config)
    anchor=best_static(fit_static)
    fit_pairs,fit_work=pair_data(fit_fs,config,anchor)
    cal_pairs,cal_work=pair_data(cal_fs,config,anchor)
    if {r.group for r in fit_pairs}&{r.group for r in cal_pairs}:raise AssertionError("FIT/CAL overlap")
    table=SwitchTable.fit(anchor,fit_pairs,min_rows=8,min_groups=3,min_gain=.005)
    allowed=calibrate_safe_switches(table,cal_pairs,min_switches=4,min_groups=2)
    safe_table=table.filtered_safe(allowed)
    gate_runs=evaluate_static(gate_fs,config)
    gate_runs["mean_switch"]=[evaluate_learned(c,config,table,False) for c in gate_fs]
    gate_runs["safe_switch"]=[evaluate_learned(c,config,safe_table,True) for c in gate_fs]
    admission={p:admit_against_baselines(trials(gate_runs[p]),{b:trials(gate_runs[b])for b in STATIC},
                        cost_penalty=.1,min_net_gain=.005,group_noninferiority=True) for p in LEARNED}
    passed=[p for p,a in admission.items()if a.admitted]
    chosen=max(passed,key=lambda p:(admission[p].candidate_utility,p))if passed else admission[LEARNED[0]].fallback
    # Gate complete and all choices frozen before novel held owners constructed.
    held=cohort(h,HELD,NOVEL)
    held_runs=evaluate_static(held,config)
    held_runs["mean_switch"]=[evaluate_learned(c,config,table,False) for c in held]
    held_runs["safe_switch"]=[evaluate_learned(c,config,safe_table,True) for c in held]
    if pins()!=before:raise RuntimeError("operator source changed during experiment")
    return {"hkb_sha256":PIN,"actual_source_sha256":before,
            "protocol":{"FIT":FIT,"residual_CAL":CAL,"GATE":GATE,"HELD":HELD,"fit_families":FIT_FAMILIES,
                        "held_families":NOVEL,"caps":CAPS,"fast_cap":FAST_CAP,"min_stage":MIN_STAGE,
                        "fit_queries":len(fit_fs),"cal_queries":len(cal_fs),"gate_queries":len(gate_fs),"held_queries":len(held),
                        "configs_fit_only":config,"min_net_gain":.005,"group_noninferiority":True,
                        "router_fee":"declared metadata tokens + 4 receipt/feature operations + max3 table lookups; static per-arm dispatch1"},
            "config_FIT":config_metrics,"FIT_static":{p:summary(r)for p,r in fit_static.items()},"FIT_pairs":fit_work,"CAL_pairs":cal_work,
            "FIT_anchor":anchor,"table_buckets":len(table.buckets),
            "supported_pairs":table.supported_pairs,"mean_positive_pairs":table.mean_pairs,"safe_positive_pairs":table.safe_pairs,
            "offline_mean_active":table.has_switches(False),"offline_safe_active":safe_table.has_switches(True),
            "CAL_safe_alternatives":sorted(allowed),
            "gate":{p:asdict(a)for p,a in admission.items()},"selected_policy":chosen,
            "gate_controls":{p:summary(r)for p,r in gate_runs.items()},"held_diagnostic":{p:summary(r)for p,r in held_runs.items()},
            "held_by_family":{p:{f:summary([r for r in rows if r["family"]==f])for f in NOVEL}for p,rows in held_runs.items()},
            "held_by_cap":{p:{str(cap):summary([r for r in rows if r["cap"]==cap])for cap in CAPS}for p,rows in held_runs.items()},
            "gate_oracle_diagnostic":grid_oracle({p:gate_runs[p]for p in STATIC}),
            "held_oracle_diagnostic":grid_oracle({p:held_runs[p]for p in STATIC})}


if __name__=="__main__":
    print(json.dumps(run(load_actual(os.environ["GOA_HKB_CORE_PATH"])),indent=2,sort_keys=True))
