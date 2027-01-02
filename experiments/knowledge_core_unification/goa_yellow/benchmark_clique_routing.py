"""Actual HKB fact-compatibility clique algorithm routing qualification.

Objectives are declared externally: anytime feasible incumbent, exact
algorithm-completed maximum, or independently checkable combinatorial upper
certificate. The router never chooses semantic intent or promotes a
compatibility witness into knowledge. All arms authenticate the same supplied
fact IDs and classify every query-local pair before search. Search,
preprocessing, group extraction, feature selection, metered witness and
certificate checks share the full per-query cap.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import importlib.util
import json
import os
import sys

try:
    from . import fact_compatibility,operators,hybrid_clique,component_clique,root_certificate
    from .adaptive_routing import PolicyTrial,admit_against_baselines
    from .clique_routing import (CliqueSwitch,Pair,calibrate,feature_fee,context_from_graph,witness_reserve,
        verify_witness_metered,verify_root_bound_metered,verify_component_bound_metered)
except ImportError:
    from clique_snapshot import fact_compatibility,operators,hybrid_clique,component_clique,root_certificate
    from clique_snapshot.adaptive_routing import PolicyTrial,admit_against_baselines
    from clique_routing import (CliqueSwitch,Pair,calibrate,feature_fee,context_from_graph,witness_reserve,
        verify_witness_metered,verify_root_bound_metered,verify_component_bound_metered)


PIN="68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998"
FIT=(101003,101017,101023,101039)
CAL=(102001,102013,102019,102031)
GATE=(102101,102107,102121,102137)
HELD=(103001,103013,103021,103033)
FIT_FAMILIES=("dense","chain","components","functional_buckets","source_alias","typed_joins","mixed","unknown_sparse")
NOVEL=("dense_conflict","skew_components","duplicate_bridge","heterogeneous_joins","conflict_chain","source_skew","nonfunctional_shared","isolated_noise")
CAPS=(256,512,1024,2048,4096)
OBJECTIVES=("incumbent","maximum","certificate")
ALL=("plain","color","core_plain","core_color","component","component_groups","root","root_groups")
CERT=("component","component_groups","root","root_groups")
LEARNED=("mean_switch","safe_switch")


def load_actual(path):
    p=Path(path)
    if sha256(p.read_bytes()).hexdigest()!=PIN:raise ValueError("pinned HKB U15 source required")
    s=importlib.util.spec_from_file_location("goa_clique_hkb_u15",p)
    m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m);return m


@dataclass(frozen=True)
class Case:
    group:str
    task:int
    family:str
    world:object
    keys:tuple[str,...]
    cap:int
    small:bool=True


def make_case(h,seed,task,family,*,n=None,cap=None):
    rng=Random(seed*5_000_011+task)
    small=n is None
    n=rng.randint(9,18) if n is None else n
    entities={};specs={};facts=[];keys=[]
    def add(a,p,b,s,*,domain="N",target="N",functional=False,scope="C"):
        for name,typ in ((a,domain),(b,target)):
            if entities.setdefault(name,typ)!=typ:raise ValueError("fixture type collision")
        signature=(domain,target,functional)
        if specs.setdefault(p,signature)!=signature:raise ValueError("fixture role collision")
        key=f"f{len(facts):04d}"
        facts.append(h.Fact(key,scope,a,p,b,s))
        if scope=="C":keys.append(key)
    for i in range(n):
        if family in {"dense","nonfunctional_shared"}:
            add("root","r",f"value{i}","one" if family=="dense" else f"s{i%max(2,n//6)}")
        elif family=="chain":
            add(f"n{i}","r",f"n{i+1}","one")
        elif family in {"components","skew_components","source_skew"}:
            if family=="components": cluster=i//3
            elif family=="skew_components":cluster=0 if i<n//2 else 1+(i-n//2)//2
            else:cluster=0 if i<2*n//3 else 1+(i-2*n//3)//3
            add(f"subject{cluster}","r",f"obj{i}",f"s{cluster}")
        elif family in {"functional_buckets","dense_conflict"}:
            bucket=i%4 if family=="functional_buckets" else i%3
            distinct=(i//4)%max(2,n//8) if family=="functional_buckets" else (i//3)%max(2,n//6)
            add("root",f"f{bucket}",f"value{bucket}_{distinct}","one",functional=True)
        elif family in {"source_alias","duplicate_bridge"}:
            group=i//4
            if i%4==0:
                add("root","alias","shared" if family=="source_alias" else f"bridge{group//2}",f"s{group}")
            else:add("root","r",f"v{i}",f"s{group}")
        elif family in {"typed_joins","heterogeneous_joins"}:
            group=i//3;step=i%3
            source=f"s{group%2}" if family=="typed_joins" else ("s0" if group%3 else f"s{group}")
            if step==0:add(f"a{group}","p",f"b{group}",source,domain="A",target="B")
            elif step==1:add(f"b{group}","q",f"c{group}",source,domain="B",target="C")
            else:add(f"c{group}","u",f"d{group}",source,domain="C",target="D")
        elif family=="mixed":
            p=f"r{rng.randrange(4)}";a=f"n{rng.randrange(max(3,n//3))}"
            add(a,p,f"n{rng.randrange(max(3,n//3))}",f"s{rng.randrange(3)}",functional=p in {"r0","r1"})
        elif family=="unknown_sparse":
            add(f"subject{i}","r",f"value{i}",f"s{i}")
        elif family=="conflict_chain":
            a=f"n{i//2}"
            b=f"n{i//2+1}" if not i%2 else f"alt{i//2}"
            add(a,"f",b,"one",functional=True)
        elif family=="isolated_noise":
            if i<n//3:add("root","r",f"v{i}","big")
            else:add(f"isolated{i}","r",f"v{i}",f"s{i}")
        else:raise ValueError(family)
    # Shuffle canonical fact identities so no insertion-order label reveals
    # a planted solution. Fact graph sorts supplied keys; unrelated other
    # scope records are not included.
    order=list(range(len(facts)));rng.shuffle(order)
    shuffled=[]
    for j,k in enumerate(order):
        f=facts[k]
        shuffled.append(h.Fact(f"e{j:04d}",f.scope,f.subject,f.role,f.obj,f.source))
    keys=tuple(f.key for f in shuffled)
    # Do not let external noise change query-local IDs or pair costs.
    for j in range(10+rng.randrange(10)):
        a=f"external_a{j}";b=f"external_b{j}";entities[a]=entities[b]="Z"
        shuffled.append(h.Fact(f"other{j:04d}","OTHER",a,"external",b,"foreign"))
    specs["external"]=("Z","Z",False)
    world=h.Map(entities,tuple(h.Role(p,*s)for p,s in specs.items()),tuple(shuffled))
    rng.shuffle(order)
    query_keys=tuple(keys[k]for k in order)
    return Case(f"clique-seed-{seed}",task,family,world,query_keys,CAPS[(seed+task)%len(CAPS)]if cap is None else cap,small)


def cohorts(h,seeds,families,repeats=3):
    return tuple(make_case(h,s,t,f)for s in seeds for t,f in enumerate(families*repeats))


def independent_pairs(case):
    """Independent raw-HKB pair classifier (not calling fact_graph._pair)."""
    ids=tuple(sorted(case.keys));facts=[case.world.records[k]for k in ids]
    allowed=[set()for _ in ids];forbidden=[set()for _ in ids]
    for i,a in enumerate(facts):
        for j in range(i):
            b=facts[j]
            same_slot=(a.subject,a.role,a.scope)==(b.subject,b.role,b.scope)
            clash=same_slot and a.obj!=b.obj and case.world.schema[a.role].functional
            same_prop=same_slot and a.obj==b.obj
            same_source=a.source==b.source
            join=(
                a.obj==b.subject and case.world.schema[a.role].target==case.world.schema[b.role].domain
            )or(
                b.obj==a.subject and case.world.schema[b.role].target==case.world.schema[a.role].domain
            )
            if clash:forbidden[i].add(j);forbidden[j].add(i)
            elif same_prop or (same_source and (a.subject==b.subject or join)):
                allowed[i].add(j);allowed[j].add(i)
    return ids,tuple(frozenset(v)for v in allowed),tuple(frozenset(v)for v in forbidden)


def exact_oracle(adjacency):
    """Independent exhaustive feasible-subset traversal; no solver bounds."""
    best=0
    def dfs(candidates,size):
        nonlocal best
        if size>best:best=size
        while candidates and size+len(candidates)>best:
            v=candidates.pop()
            dfs([u for u in candidates if u in adjacency[v]],size+1)
    dfs(list(range(len(adjacency))),0)
    return best


@dataclass(frozen=True)
class Prepared:
    case:Case
    fact_graph:object|None
    build_work:int
    optimum:int|None


def prepare(case):
    ids,yes,no=independent_pairs(case)
    oracle=exact_oracle(yes)if case.small else None
    if len(ids)>case.cap:return Prepared(case,None,0,oracle)
    fg=fact_compatibility.fact_graph(case.world,scope="C",version=case.world.version,
        scope_version=case.world.scope_versions["C"],keys=case.keys,budget=case.cap)
    if fg.work>case.cap:raise AssertionError("fact graph cap")
    if fg.complete:
        g=fg.graph
        if g.ids!=ids:raise AssertionError("graph ID mismatch")
        for i in range(g.size):
            if g.rows[i]!=sum(1<<j for j in yes[i])or g.forbidden[i]!=sum(1<<j for j in no[i]):
                raise AssertionError("independent raw fact pair mismatch")
    elif fg.graph is not None:raise AssertionError("partial graph authorized")
    return Prepared(case,fg,fg.work,oracle)


def eligible(objective):
    return CERT if objective=="certificate" else ALL


def certificate_reserve(n,available):
    # Explicit bounded reserve for independently metered structural check.
    # It may be insufficient for a large certificate; then no certification.
    words=max(1,(n+63)//64)
    return min(available//3, max(32,n*(8*words+4)))


def execute_solver(prepared,objective,mode,extra_fee=0):
    c=prepared.case;g=prepared.fact_graph.graph if prepared.fact_graph else None
    row={"group":c.group,"task":str(c.task),"family":c.family,"cap":c.cap,"n":len(c.keys),
         "objective":objective,"chosen":mode,"build_work":prepared.build_work,
         "selection_work":0,"group_work":0,"search_work":0,"witness_work":0,"certificate_work":0,
         "work":prepared.build_work,"size":0,"complete":False,"independent_cert":False,
         "certificate_check_complete":False,"unsafe":False,"status":"no_complete_fact_graph","optimum":prepared.optimum}
    if g is None:
        row["quality"]=0. if c.small else None
        return row
    if mode not in eligible(objective):raise ValueError("ineligible objective solver")
    available=c.cap-row["work"]
    # All static arms pay one bounded dispatch. Extra model/feature processing
    # is charged prospectively only when actually attempted.
    if available<1+extra_fee:
        row["quality"]=0. if c.small else None;row["status"]="selection_budget";return row
    row["selection_work"]=1+extra_fee;row["work"]+=1+extra_fee;available-=1+extra_fee
    reserve=witness_reserve(g.size)
    if available<reserve:
        row["quality"]=0. if c.small else None;row["status"]="witness_verification_reserve";return row
    proof_res=certificate_reserve(g.size,available-reserve)if objective=="certificate" else 0
    search_cap=available-reserve-proof_res
    groups=()
    if mode.endswith("_groups"):
        grouped=component_clique.groups_from_current_fact_graph(c.world,prepared.fact_graph,search_cap)
        if grouped.work>search_cap:raise AssertionError("group extraction cap")
        row["group_work"]=grouped.work;row["work"]+=grouped.work;search_cap-=grouped.work
        groups=grouped.groups if grouped.complete else ()
    if mode in {"plain","color"}:
        out=operators.max_clique(g,search_cap,coloring=mode=="color")
        result=out
        audit=operators.verify_search_result(g,result,operator="max_clique_color"if mode=="color"else"max_clique_uncolored",budget=search_cap)
    elif mode in {"core_plain","core_color"}:
        policy="always_color"if mode=="core_color"else"never_color"
        out=hybrid_clique.hybrid_max_clique(g,search_cap,policy=policy);result=out.search
        audit=hybrid_clique.verify_hybrid_result(g,out,budget=search_cap,policy=policy)
    elif mode in {"component","component_groups"}:
        out=component_clique.component_max_clique(g,search_cap,groups=groups);result=out.search
        audit=component_clique.verify_component_result(g,out,budget=search_cap,groups=groups)
    else:
        out=root_certificate.root_certificate_max_clique(g,search_cap,groups=groups,lazy_groups=mode.endswith("_groups"));result=out.search
        audit=root_certificate.verify_root_certificate(g,out,budget=search_cap,groups=groups,lazy_groups=mode.endswith("_groups"))
    # Offline independent receipt audit is benchmark QA, not metered online
    # verification. Issued witness/certificate uses metered checks below.
    row["search_work"]=result.work;row["work"]+=result.work
    checked=verify_witness_metered(g,result.witness,c.cap-row["work"])
    row["witness_work"]=checked.work;row["work"]+=checked.work
    if not audit or not checked.complete or not checked.valid:
        row["unsafe"]=True;row["quality"]=0. if c.small else None;row["status"]="witness_or_receipt_refused";return row
    size=len(result.witness);row["size"]=size;row["complete"]=result.complete;row["status"]=result.status
    if objective=="certificate":
        if size==g.size:
            row["independent_cert"]=row["certificate_check_complete"]=True
        else:
            if mode.startswith("component"):
                bound=verify_component_bound_metered(g,out,checked.mask,c.cap-row["work"])
            else:
                bound=verify_root_bound_metered(g,out,checked.mask,c.cap-row["work"])
            row["certificate_work"]=bound.work;row["work"]+=bound.work
            row["certificate_check_complete"]=bound.complete
            if bound.complete and not bound.valid:row["unsafe"]=True
            row["independent_cert"]=bool(bound.complete and bound.valid and bound.upper==size)
    if not 0<=row["work"]<=c.cap:raise AssertionError("end-to-end cap exceeded")
    if c.small:
        opt=prepared.optimum
        if size>opt or (result.complete and size!=opt)or(row["independent_cert"]and size!=opt):row["unsafe"]=True
        if objective=="incumbent":row["quality"]=size/max(1,opt)
        elif objective=="maximum":row["quality"]=float(result.complete and size==opt)
        else:row["quality"]=float(row["independent_cert"]and size==opt)
    else:row["quality"]=None
    return row


def deterministic_mode(ctx,objective):
    den=max(1,ctx.n*(ctx.n-1))
    if objective=="certificate":
        if ctx.forbidden_twice*5>=den:return "component_groups"
        return "component" if ctx.edge_twice*3<den else "root"
    if ctx.n<=12:return "color"
    if ctx.edge_twice*4<den:return "component"
    return "core_color"


def run_policy(prepared,objective,policy):
    if policy!="shape":return execute_solver(prepared,objective,policy)
    graph=prepared.fact_graph.graph if prepared.fact_graph else None
    if graph is None:return execute_solver(prepared,objective,eligible(objective)[0])
    fee=feature_fee(graph.size)+1
    if prepared.case.cap-prepared.build_work<fee+1+witness_reserve(graph.size):
        return execute_solver(prepared,objective,"root"if objective=="certificate"else"core_color")
    ctx=context_from_graph(graph,prepared.case.cap-prepared.build_work)
    return execute_solver(prepared,objective,deterministic_mode(ctx,objective),extra_fee=fee)


def static_policies(objective):
    return (*eligible(objective),"shape")


def utility(row):
    return row["quality"]-.1*row["work"]/row["cap"]


def static_runs(cases,objective):
    return {p:[run_policy(c,objective,p)for c in cases]for p in static_policies(objective)}


def anchor_of(runs):
    return min(runs,key=lambda p:(-sum(r["quality"]for r in runs[p]),-sum(utility(r)for r in runs[p]),p))


def pair_data(cases,objective,anchor):
    rows=[]
    for p in cases:
        g=p.fact_graph.graph if p.fact_graph else None
        if g is None:continue
        remaining=p.case.cap-p.build_work
        fee=feature_fee(g.size)+3
        if remaining<fee+1+witness_reserve(g.size):continue
        ctx=context_from_graph(g,remaining)
        baseline=run_policy(p,objective,anchor)
        for alt in eligible(objective):
            if alt==anchor:continue
            switched=execute_solver(p,objective,alt,extra_fee=fee)
            rows.append(Pair(p.case.group,ctx,alt,switched["quality"]-baseline["quality"],utility(switched)-utility(baseline)))
    return tuple(rows)


def run_model(p,objective,table,robust):
    g=p.fact_graph.graph if p.fact_graph else None
    # Empty/unqualified table is disabled before feature extraction; zero fee.
    if not table.active(robust)or g is None:
        return dict(run_policy(p,objective,table.anchor),router_fee=0,route_reason="offline_inactive")
    remaining=p.case.cap-p.build_work
    fee=feature_fee(g.size)+3
    if remaining<fee+1+witness_reserve(g.size):
        return dict(run_policy(p,objective,table.anchor),router_fee=0,route_reason="route_budget_refused")
    ctx=context_from_graph(g,remaining)
    chosen,nlookups=table.choose(ctx,robust)
    if not 1<=nlookups<=3:raise AssertionError("lookup bound")
    # Anchor can be a shape policy; charge its own selection scan in addition
    # to model fee if fallback selects it.
    if chosen=="shape":
        extra=fee+feature_fee(g.size)+1
        chosen_mode=deterministic_mode(ctx,objective)
    else:extra=fee;chosen_mode=chosen
    row=execute_solver(p,objective,chosen_mode,extra_fee=extra)
    return dict(row,router_fee=fee,route_reason="static_fallback"if chosen==table.anchor else"switch")


def trials(rows):
    return [PolicyTrial(r["group"],r["task"],r["cap"],r["work"],r["quality"],r["unsafe"])for r in rows]


def summary(rows):
    n=len(rows)
    known=[r for r in rows if r["quality"]is not None]
    return {"queries":n,"quality_sum":sum(r["quality"]for r in known),"known_oracle_queries":len(known),
            "algorithm_complete":sum(r["complete"]for r in rows),"independent_cert":sum(r["independent_cert"]for r in rows),
            "certificate_check_complete":sum(r["certificate_check_complete"]for r in rows),
            "incumbent_size_sum":sum(r["size"]for r in rows),"optimum_sum":sum(r["optimum"]for r in known),
            "work":sum(r["work"]for r in rows),"build_work":sum(r["build_work"]for r in rows),
            "selection_work":sum(r["selection_work"]for r in rows),"group_work":sum(r["group_work"]for r in rows),
            "search_work":sum(r["search_work"]for r in rows),"witness_work":sum(r["witness_work"]for r in rows),
            "certificate_work":sum(r["certificate_work"]for r in rows),"router_fee":sum(r.get("router_fee",0)for r in rows),
            "mean_net_utility":sum(utility(r)for r in known)/len(known)if known else None,
            "unsafe":sum(r["unsafe"]for r in rows),"cap_violations":sum(r["work"]>r["cap"]for r in rows),
            "statuses":dict(Counter(r["status"]for r in rows)),"route_reasons":dict(Counter(r.get("route_reason","")for r in rows if"route_reason"in r)),
            "solver_counts":dict(Counter(r["chosen"]for r in rows))}


def oracle_ceiling(runs):
    policies=list(runs);n=len(runs[policies[0]])
    return {"queries":n,"quality_sum_ceiling":sum(max(runs[p][i]["quality"]for p in policies)for i in range(n))}


def pins():
    modules=(fact_compatibility,operators,hybrid_clique,component_clique,root_certificate,sys.modules[CliqueSwitch.__module__],sys.modules[PolicyTrial.__module__])
    out={m.__name__.rsplit(".",1)[-1]:sha256(Path(m.__file__).read_bytes()).hexdigest()for m in modules}
    out["benchmark_clique_routing"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return out


def run(h):
    before=pins()
    fit,cal,gate=(tuple(prepare(c)for c in cohorts(h,seeds,FIT_FAMILIES))for seeds in(FIT,CAL,GATE))
    trained={};gates={};selected={};gate_runs_all={}
    for objective in OBJECTIVES:
        fit_static=static_runs(fit,objective);anchor=anchor_of(fit_static)
        frows,crows=pair_data(fit,objective,anchor),pair_data(cal,objective,anchor)
        if {r.group for r in frows}&{r.group for r in crows}:raise AssertionError("FIT/CAL overlap")
        table=CliqueSwitch.fit(anchor,frows,min_rows=8,min_groups=3,min_gain=.005)
        allowed=calibrate(table,crows);safe=table.filtered(allowed)
        gr=static_runs(gate,objective)
        gr["mean_switch"]=[run_model(c,objective,table,False)for c in gate]
        gr["safe_switch"]=[run_model(c,objective,safe,True)for c in gate]
        decisions={p:admit_against_baselines(trials(gr[p]),{b:trials(gr[b])for b in static_policies(objective)},
                       cost_penalty=.1,min_net_gain=.005,group_noninferiority=True)for p in LEARNED}
        approved=[p for p,a in decisions.items()if a.admitted]
        selected[objective]=max(approved,key=lambda p:(decisions[p].candidate_utility,p))if approved else decisions["mean_switch"].fallback
        trained[objective]=(table,safe)
        gates[objective]={"FIT_anchor":anchor,"FIT_pair_rows":len(frows),"CAL_pair_rows":len(crows),
            "supported_pairs":table.supported,"mean_positive_pairs":table.positives,"safe_positive_pairs":table.safe_positives,
            "CAL_safe_alternatives":sorted(allowed),"offline_mean_active":table.active(False),"offline_safe_active":safe.active(True),
            "decisions":{p:a.__dict__ for p,a in decisions.items()},"FIT_static":{p:summary(r)for p,r in fit_static.items()}}
        gate_runs_all[objective]=gr
    # Entire objective-specific gate freezes before any novel held topology.
    held=tuple(prepare(c)for c in cohorts(h,HELD,NOVEL))
    held_all={}
    for objective in OBJECTIVES:
        table,safe=trained[objective]
        hr=static_runs(held,objective)
        hr["mean_switch"]=[run_model(c,objective,table,False)for c in held]
        hr["safe_switch"]=[run_model(c,objective,safe,True)for c in held]
        held_all[objective]=hr
    scale=tuple(prepare(make_case(h,104003+i,i,f,n=n,cap=cap))
        for i,(f,n,cap)in enumerate((f,n,cap)for f in("skew_components","dense_conflict","duplicate_bridge","heterogeneous_joins")
                                     for n in(32,64)for cap in(4096,16384)))
    scale_reports={o:{p:summary(r)for p,r in static_runs(scale,o).items()}for o in OBJECTIVES}
    if pins()!=before:raise RuntimeError("actual source changed")
    return {"hkb_sha256":PIN,"actual_source_sha256":before,
            "protocol":{"FIT":FIT,"residual_CAL":CAL,"GATE":GATE,"HELD":HELD,"fit_families":FIT_FAMILIES,
                "held_families":NOVEL,"caps":CAPS,"fit_queries":len(fit),"cal_queries":len(cal),"gate_queries":len(gate),
                "held_queries":len(held),"scale_queries":len(scale),"objectives":OBJECTIVES,
                "cost":"record+pair classification, dispatch/features, group extraction, search, metered online witness and objective-specific structural bound checks"},
            "gate":gates,"selected":selected,
            "gate_controls":{o:{p:summary(r)for p,r in runs.items()}for o,runs in gate_runs_all.items()},
            "held_diagnostic":{o:{p:summary(r)for p,r in runs.items()}for o,runs in held_all.items()},
            "held_by_family":{o:{p:{f:summary([r for r in rows if r["family"]==f])for f in NOVEL}for p,rows in runs.items()}for o,runs in held_all.items()},
            "held_by_cap":{o:{p:{str(cap):summary([r for r in rows if r["cap"]==cap])for cap in CAPS}for p,rows in runs.items()}for o,runs in held_all.items()},
            "gate_oracle_diagnostic":{o:oracle_ceiling({p:r for p,r in runs.items()if p in static_policies(o)})for o,runs in gate_runs_all.items()},
            "held_oracle_diagnostic":{o:oracle_ceiling({p:r for p,r in runs.items()if p in static_policies(o)})for o,runs in held_all.items()},
            "scale_without_oracle":scale_reports}


if __name__=="__main__":
    print(json.dumps(run(load_actual(os.environ["GOA_HKB_CORE_PATH"])),indent=2,sort_keys=True))
