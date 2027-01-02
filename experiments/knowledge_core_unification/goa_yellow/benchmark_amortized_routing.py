"""Amortized regime routing across sequential actual HKB clique-query episodes.

A workload episode is declared with a typed objective (incumbent/maximum/
certificate), not a hidden topology label. One bounded first-query graph
feature scan may compile a fixed solver choice for the remaining episode.
The table contains only group-balanced verified quality/cost deltas from FIT
episodes; no remembered HKB facts, entities, answers, graphs, or owner IDs.
Cold-start feature/table/compile fees are included in the first query's
full cap, not amortized away in accounting. Optional prospective drift guard
uses only metered actual issued-result receipts, never held oracle labels.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

try:
    from . import benchmark_clique_routing as cq, clique_routing as cr
    from .adaptive_routing import PolicyTrial,admit_against_baselines
except ImportError:
    import benchmark_clique_routing as cq
    import clique_routing as cr
    from clique_snapshot.adaptive_routing import PolicyTrial,admit_against_baselines


FIT=(111001,111017,111029,111031)
CAL=(112019,112027,112031,112033)
GATE=(112101,112117,112127,112129)
HELD=(113003,113011,113017,113021)
EP_LEN=8
CAPS=(512,1024,2048,4096)
# Hidden generators *only* for fixture construction and stratification.
FIT_REGIMES=(("dense","functional_buckets"),("components","unknown_sparse"),
             ("source_alias","mixed"),("typed_joins","chain"))
NOVEL_REGIMES=(("dense_conflict","nonfunctional_shared"),("skew_components","isolated_noise"),
               ("duplicate_bridge","source_skew"),("heterogeneous_joins","conflict_chain"))
SHIFT=("stable","topology_shift","budget_shift","both_shift")
LEARNED=("amortized_mean","amortized_safe","amortized_safe_drift")
FIXED={"incumbent":"core_color","maximum":"core_color","certificate":"root"}


@dataclass(frozen=True)
class Episode:
    group:str
    task:int
    shift:str
    cases:tuple


def episodes(h,seeds,regimes):
    out=[]
    for seed in seeds:
        for index in range(8):
            regime=regimes[index%len(regimes)]
            shift=SHIFT[(index+seed)%len(SHIFT)]
            initial_cap=CAPS[(index+seed//3)%len(CAPS)]
            cases=[]
            for j in range(EP_LEN):
                # Multiple independently generated owners per context.
                # A prospective hidden shift changes topology/cap at midpoint,
                # never a feature or a trigger supplied to the model.
                current=regimes[(index+1)%len(regimes)] if j>=EP_LEN//2 and shift in{"topology_shift","both_shift"}else regime
                family=current[(j+seed)%len(current)]
                cap=initial_cap//2 if j>=EP_LEN//2 and shift in{"budget_shift","both_shift"}else initial_cap
                # Fresh per-query randomized actual HKB observations and
                # canonical fact order from fixture seed; no cross-query facts.
                qseed=seed*1009+index*17+j
                case=cq.make_case(h,qseed,j,family,cap=cap)
                cases.append(cq.prepare(case))
            out.append(Episode(f"episode-seed-{seed}",index,shift,tuple(cases)))
    return tuple(out)


def policies(objective):
    return (*cq.eligible(objective),"shape","compiled_shape")


def first_context(ep):
    p=ep.cases[0];g=p.fact_graph.graph if p.fact_graph else None
    if g is None:return None,0
    remaining=p.case.cap-p.build_work
    # Declared token-free clique objective is already given. First-query row
    # features are scanned at same cost as per-query shape rule; max 3 key
    # lookups + bounded 4 compile-state operations are precharged.
    fee=cr.feature_fee(g.size)+3+4
    if remaining<fee+1+cr.witness_reserve(g.size):return None,0
    return cr.context_from_graph(g,remaining),fee


def compiled_shape_context(ep):
    p=ep.cases[0];g=p.fact_graph.graph if p.fact_graph else None
    if g is None:return None,0
    fee=cr.feature_fee(g.size)+1+4
    remaining=p.case.cap-p.build_work
    if remaining<fee+1+cr.witness_reserve(g.size):return None,0
    return cr.context_from_graph(g,remaining),fee


def fixed_fallback(objective):
    return FIXED[objective]


def execute_single(prepared,objective,policy,extra=0):
    """Charge bounded episode compile/monitor fee prospectively."""
    if policy in cq.eligible(objective):
        return cq.execute_solver(prepared,objective,policy,extra_fee=extra)
    if policy=="shape":
        g=prepared.fact_graph.graph if prepared.fact_graph else None
        if g is None:return cq.execute_solver(prepared,objective,FIXED[objective],extra_fee=extra)
        fee=cr.feature_fee(g.size)+1+extra
        if prepared.case.cap-prepared.build_work<fee+1+cr.witness_reserve(g.size):
            return cq.execute_solver(prepared,objective,FIXED[objective],extra_fee=extra)
        ctx=cr.context_from_graph(g,prepared.case.cap-prepared.build_work)
        return cq.execute_solver(prepared,objective,cq.deterministic_mode(ctx,objective),extra_fee=fee)
    raise ValueError(policy)


def observed_poor(row,objective,reference=None):
    """Prospective drift signal from issued receipts, not exact-oracle label."""
    if objective=="certificate":return not row["independent_cert"]
    if objective=="maximum":return not row["complete"]
    # Checked feasible witness size / declared graph size; this is not
    # optimum-normalized quality and is used only as a performance alarm.
    fraction=row["size"]/max(1,row["n"])
    return fraction==0 or(reference is not None and fraction<reference*.5)


def episode_record(ep,objective,rows,*,compiled,paid,anchor,selected,drift_switches,compile_fee,monitor_fee,reason):
    n=len(rows);cap=sum(r["cap"]for r in rows);work=sum(r["work"]for r in rows)
    if any(r["quality"]is None for r in rows):raise AssertionError("episode requires independent small oracle")
    return {"group":ep.group,"task":str(ep.task),"shift":ep.shift,"objective":objective,"queries":n,"cap":cap,
            "work":work,"quality":sum(r["quality"]for r in rows)/n,
            "quality_sum":sum(r["quality"]for r in rows),"cold_quality":rows[0]["quality"],
            "cold_work":rows[0]["work"],"post_cold_quality_sum":sum(r["quality"]for r in rows[1:]),
            "pre_shift_quality":sum(r["quality"]for r in rows[:n//2]),
            "post_shift_quality":sum(r["quality"]for r in rows[n//2:]),
            "unsafe":any(r["unsafe"]for r in rows),"cap_violations":sum(r["work"]>r["cap"]for r in rows),
            "algorithm_complete":sum(r["complete"]for r in rows),"independent_cert":sum(r["independent_cert"]for r in rows),
            "incumbent_sum":sum(r["size"]for r in rows),"build_work":sum(r["build_work"]for r in rows),
            "selection_work":sum(r["selection_work"]for r in rows),"compile_fee":compile_fee,"monitor_fee":monitor_fee,
            "compiled":compiled,"switched":compiled and selected!=anchor,"paid":paid,
            "anchor":anchor,"selected":selected,"drift_switches":drift_switches,"reason":reason,
            "solvers":tuple(r["chosen"]for r in rows)}


def run_episode(ep,objective,policy,*,anchor=None,forced=None,table=None,robust=False,drift=False):
    """Evaluate one episode prospectively; never consult future cases."""
    anchor=anchor or FIXED[objective]
    compile_fee=0;compiled=False;selected=policy;reason="static";monitor_fee=0;drift_switches=0
    if policy=="compiled_shape":
        ctx,fee=compiled_shape_context(ep)
        if ctx is None:selected=anchor;reason="compile_budget_refused"
        else:selected=cq.deterministic_mode(ctx,objective);compile_fee=fee;compiled=True;reason="compiled_shape"
    elif forced is not None:
        # FIT/CAL counterfactual actions pay precisely the same compile fee
        # on first query; baseline anchor is evaluated unrestricted separately.
        ctx,fee=first_context(ep)
        if ctx is None:selected=anchor;reason="compile_budget_refused"
        else:selected=forced;compile_fee=fee;compiled=True;reason="fit_forced_compilation"
    elif table is not None:
        # Offline disable is checked before any row scan/compile fee.
        if not table.active(robust):selected=anchor;reason="offline_inactive"
        else:
            ctx,fee=first_context(ep)
            if ctx is None:selected=anchor;reason="compile_budget_refused"
            else:
                selected,lookups=table.choose(ctx,robust)
                if not 1<=lookups<=3:raise AssertionError("compile lookup cap")
                compile_fee=fee;compiled=True;reason="compiled_safe"if robust else"compiled_mean"
    # If the FIT anchor itself is a deterministic compiled-shape policy,
    # choosing it must preserve that baseline's one-time feature fee.
    base_selected=selected
    shape_fee=0
    if selected=="compiled_shape":
        ctx,fee=compiled_shape_context(ep)
        if ctx is None:selected=FIXED[objective]
        else:selected=cq.deterministic_mode(ctx,objective);shape_fee=fee
    rows=[];consecutive_poor=0;reference=None;current=selected
    for i,p in enumerate(ep.cases):
        fee=(compile_fee+shape_fee)if i==0 else 0
        # Drift monitoring only on an actual compiled alternative; pay one
        # explicit observation bookkeeping unit prospectively per query.
        monitoring=drift and compiled and base_selected!=anchor and not drift_switches
        if monitoring and p.case.cap-p.build_work>=fee+2:
            fee+=1;monitor_fee+=1
        else:monitoring=False
        row=execute_single(p,objective,current,extra=fee)
        rows.append(row)
        if monitoring:
            poor=observed_poor(row,objective,reference)
            if reference is None and row["size"]>0:reference=row["size"]/max(1,row["n"])
            consecutive_poor=consecutive_poor+1 if poor else 0
            if consecutive_poor>=2 and i+1<len(ep.cases):
                # Prospective fallback only. No alternative is fitted from
                # held oracle labels. Compiled-shape anchor collapses to the
                # fixed no-learning fallback rather than a new hidden scan.
                current=FIXED[objective]if anchor=="compiled_shape"else anchor
                drift_switches+=1
    return episode_record(ep,objective,rows,compiled=compiled,paid=bool(compile_fee+shape_fee),
                          anchor=anchor,selected=base_selected,drift_switches=drift_switches,
                          compile_fee=compile_fee+shape_fee,monitor_fee=monitor_fee,reason=reason)


def utility(row):
    return row["quality"]-.1*row["work"]/row["cap"]


def static_runs(eps,objective):
    return {p:[run_episode(e,objective,p)for e in eps]for p in policies(objective)}


def best_anchor(runs):
    return min(runs,key=lambda p:(-sum(r["quality"]for r in runs[p]),-sum(utility(r)for r in runs[p]),p))


def pair_data(eps,objective,anchor):
    rows=[];compile_fees=0;query_work=0;executed=0
    for e in eps:
        ctx,fee=first_context(e)
        if ctx is None:continue
        baseline=run_episode(e,objective,anchor)
        query_work+=baseline["work"];executed+=baseline["queries"]
        for alt in cq.eligible(objective):
            if alt==anchor:continue
            switched=run_episode(e,objective,"fit",anchor=anchor,forced=alt)
            rows.append(cr.Pair(e.group,ctx,alt,switched["quality"]-baseline["quality"],utility(switched)-utility(baseline)))
            compile_fees+=switched["compile_fee"];query_work+=switched["work"];executed+=switched["queries"]
    return tuple(rows),{"paired_episodes":len(rows),"query_executions":executed,"total_query_work":query_work,"compile_fees":compile_fees}


def trials(rows):
    return [PolicyTrial(r["group"],r["task"],r["cap"],r["work"],r["quality"],r["unsafe"]or bool(r["cap_violations"]))for r in rows]


def summary(rows):
    n=len(rows)
    return {"episodes":n,"queries":sum(r["queries"]for r in rows),"quality_sum":sum(r["quality_sum"]for r in rows),
            "mean_episode_quality":sum(r["quality"]for r in rows)/n,"mean_episode_utility":sum(utility(r)for r in rows)/n,
            "cold_quality_sum":sum(r["cold_quality"]for r in rows),"cold_work":sum(r["cold_work"]for r in rows),
            "post_cold_quality_sum":sum(r["post_cold_quality_sum"]for r in rows),
            "pre_shift_quality":sum(r["pre_shift_quality"]for r in rows),"post_shift_quality":sum(r["post_shift_quality"]for r in rows),
            "work":sum(r["work"]for r in rows),"build_work":sum(r["build_work"]for r in rows),
            "selection_work":sum(r["selection_work"]for r in rows),"compile_fee":sum(r["compile_fee"]for r in rows),
            "monitor_fee":sum(r["monitor_fee"]for r in rows),"compiled":sum(r["compiled"]for r in rows),
            "compiled_switches":sum(r["switched"]for r in rows),"drift_fallbacks":sum(r["drift_switches"]for r in rows),
            "unsafe_episodes":sum(r["unsafe"]for r in rows),"cap_violations":sum(r["cap_violations"]for r in rows),
            "algorithm_complete":sum(r["algorithm_complete"]for r in rows),"independent_cert":sum(r["independent_cert"]for r in rows),
            "incumbent_sum":sum(r["incumbent_sum"]for r in rows),"reasons":dict(Counter(r["reason"]for r in rows)),
            "solver_counts":dict(Counter(s for r in rows for s in r["solvers"]))}


def run(h):
    before={m.__name__:sha256(Path(m.__file__).read_bytes()).hexdigest()for m in(cq,cr)}
    fit,cal,gate=(episodes(h,seeds,FIT_REGIMES)for seeds in(FIT,CAL,GATE))
    models={};gates={};selected={};gate_runs_all={}
    for objective in cq.OBJECTIVES:
        fit_static=static_runs(fit,objective);anchor=best_anchor(fit_static)
        frows,fmetrics=pair_data(fit,objective,anchor);crows,cmetrics=pair_data(cal,objective,anchor)
        if {r.group for r in frows}&{r.group for r in crows}:raise AssertionError("FIT/CAL overlap")
        table=cr.CliqueSwitch.fit(anchor,frows,min_rows=8,min_groups=3,min_gain=.005)
        allowed=cr.calibrate(table,crows);safe=table.filtered(allowed)
        gr=static_runs(gate,objective)
        gr["amortized_mean"]=[run_episode(e,objective,"learned",anchor=anchor,table=table)for e in gate]
        gr["amortized_safe"]=[run_episode(e,objective,"learned",anchor=anchor,table=safe,robust=True)for e in gate]
        gr["amortized_safe_drift"]=[run_episode(e,objective,"learned",anchor=anchor,table=safe,robust=True,drift=True)for e in gate]
        admission={p:admit_against_baselines(trials(gr[p]),{b:trials(gr[b])for b in policies(objective)},
                    min_net_gain=.005,cost_penalty=.1,group_noninferiority=True)for p in LEARNED}
        approved=[p for p,a in admission.items()if a.admitted]
        selected[objective]=max(approved,key=lambda p:(admission[p].candidate_utility,p))if approved else admission[LEARNED[0]].fallback
        models[objective]=(anchor,table,safe)
        gates[objective]={"FIT_anchor":anchor,"FIT_pairs":fmetrics,"CAL_pairs":cmetrics,"supported_pairs":table.supported,
            "mean_positive_pairs":table.positives,"safe_positive_pairs":table.safe_positives,
            "CAL_safe_alternatives":sorted(allowed),"offline_mean_active":table.active(False),"offline_safe_active":safe.active(True),
            "admission":{p:a.__dict__ for p,a in admission.items()},"FIT_static":{p:summary(r)for p,r in fit_static.items()}}
        gate_runs_all[objective]=gr
    # All choices locked before novel owner/topology/cap-shift sequence.
    held=episodes(h,HELD,NOVEL_REGIMES)
    held_runs_all={}
    for objective in cq.OBJECTIVES:
        anchor,table,safe=models[objective]
        hr=static_runs(held,objective)
        hr["amortized_mean"]=[run_episode(e,objective,"learned",anchor=anchor,table=table)for e in held]
        hr["amortized_safe"]=[run_episode(e,objective,"learned",anchor=anchor,table=safe,robust=True)for e in held]
        hr["amortized_safe_drift"]=[run_episode(e,objective,"learned",anchor=anchor,table=safe,robust=True,drift=True)for e in held]
        held_runs_all[objective]=hr
    after={m.__name__:sha256(Path(m.__file__).read_bytes()).hexdigest()for m in(cq,cr)}
    if before!=after:raise RuntimeError("actual benchmark source changed")
    return {"hkb_sha256":cq.PIN,"actual_clique_source_sha256":cq.pins(),"episode_source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
            "protocol":{"FIT":FIT,"residual_CAL":CAL,"GATE":GATE,"HELD":HELD,"episodes_per_split":len(fit),
                "queries_per_episode":EP_LEN,"fit_queries":len(fit)*EP_LEN,"held_queries":len(held)*EP_LEN,
                "fit_regime_generators":FIT_REGIMES,"held_regime_generators":NOVEL_REGIMES,"shifts":SHIFT,"caps":CAPS,
                "declared_context":"typed objective; first actual local graph features only, hidden family/shift not inputs",
                "compile_fee":"first-query feature scan + <=3 table lookups +4 compile state; inactive offline zero fee",
                "drift_fee":"1 prospective receipt-bookkeeping per monitored query; observed witness/complete/cert only; no held oracle input"},
            "gate":gates,"selected":selected,
            "gate_controls":{o:{p:summary(r)for p,r in runs.items()}for o,runs in gate_runs_all.items()},
            "held_diagnostic":{o:{p:summary(r)for p,r in runs.items()}for o,runs in held_runs_all.items()},
            "held_by_shift":{o:{p:{s:summary([r for r in rows if r["shift"]==s])for s in SHIFT}
                    for p,rows in runs.items()}for o,runs in held_runs_all.items()}}


if __name__=="__main__":
    print(json.dumps(run(cq.load_actual(os.environ["GOA_HKB_CORE_PATH"])),indent=2,sort_keys=True))
