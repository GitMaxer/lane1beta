"""Wave47 fixed paired-seed native benchmark: chemistry shifts, remaps, noise.
Actual only learning; adaptive modes can probe prior TRAIN inputs with the
one actual update, no evaluation data, task labels or environment IDs given
to the controller. No comparisons of counterfactual weight updates.
"""
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter_ns

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch
from audit_plasticity_credit import (make_owner,schedule,train_episode,eval_mesh,
                                      EPISODES,POLICY)
from native_plasticity_credit import NativeCreditSession,NATIVE_SOURCE_SHA256
from native_metaplasticity import AdaptiveCreditSession,MODES as META_MODES
from metaplasticity import MetaPolicy

SEEDS=(4703,4709,4721,4723,4733,4751)
REGIMES=("reliable","inverted","switching","noisy_switching")
MODES=("native_budget","history_budget","dual_chemical","full",
       "history_chemical_fixed","history_protected_fixed","history_soft_fixed",
       "history_remap","meta_no_protection","meta")
META=MetaPolicy()
SWITCH=("long_reliable","long_inverted","short_neutral",
        "long_reliable","long_inverted","long_neutral")


def fixture(seed,regime):
    labels,episodes=schedule(seed,"long_neutral")
    rng=np.random.default_rng(seed+970_000)
    noise=np.random.default_rng(seed+980_000)
    out=[]
    for i,ep in enumerate(episodes):
        e=dict(ep)
        e["regime"] = ("long_reliable" if regime=="reliable" else
                       "long_inverted" if regime=="inverted" else SWITCH[i//12])
        if e["regime"]=="short_neutral":
            e["distractions"]=e["distractions"][:int(rng.integers(2,5))]
        e["true_target"]=e["target"]
        e["corrupted"]=False
        if regime=="noisy_switching" and noise.random()<.15:
            e["target"]=(e["target"]+int(noise.integers(1,4)))%4
            e["corrupted"]=True
        out.append(e)
    return labels,out


def experiment(seed,regime,mode,labels,episodes):
    start=perf_counter_ns()
    adaptive=mode in META_MODES
    owner=make_owner(seed)
    s=AdaptiveCreditSession(owner,mode,POLICY,META) if adaptive else NativeCreditSession(owner,mode,POLICY)
    points={"0":eval_mesh(s,labels,seed)}
    receipts=[]
    peak_anchor=0
    for i,ep in enumerate(episodes,1):
        # Only the actually observed spikes, chemistry and noisy-or-clean
        # teaching vector cross the session boundary (no task/regime IDs).
        r=train_episode(s,ep,ep["regime"])
        rr=asdict(r)
        if adaptive:
            rr.update(rr.pop("native"))
            peak_anchor=max(peak_anchor,s.retained_anchor_tensor_bytes)
        assert rr["proposed_mass"]<=POLICY.budget*(1+1e-10)
        assert rr["scale"]<=POLICY.max_scale
        receipts.append(rr)
        if i%12==0: points[str(i)]=eval_mesh(s,labels,seed)
    assert s.next_tick==sum(1+len(e["distractions"]) for e in episodes)
    snap=s.snapshot()
    assert snap.total_steps==s.next_tick
    assert snap.total_updates==sum(r["scale"]>0 for r in receipts)
    totals={k:sum(r[k] for r in receipts) for k in ("raw_mass","routed_mass",
                  "proposed_mass","actual_l1","recurrent_l1","opposed_mass",
                  "suppressed_mass","routing_ns","native_learn_ns")}
    totals.update(budget_utilization=totals["proposed_mass"]/(len(episodes)*POLICY.budget),
                  native_integrate_ns=s.native_integrate_ns,
                  all_observation_and_reward_routing_ns=s.routing_ns,
                  elapsed_with_eval_ns=perf_counter_ns()-start,
                  retained_router_array_bytes=s.router.retained_bytes,
                  peak_anchor_tensor_bytes=peak_anchor,logical_ticks=s.next_tick,
                  native_updates=snap.total_updates,
                  probe_ns=s.probe_ns if adaptive else 0,
                  probe_calls=s.probe_calls if adaptive else 0,
                  meta_ns=s.meta_ns if adaptive else 0)
    telemetry={}
    if adaptive:
        assert totals["probe_calls"]==sum(r["probe_calls"] for r in receipts)
        assert totals["probe_calls"]<=3*sum(r["probe"] for r in receipts)
        assert all(r["probe"] or r["current_gain"] is None for r in receipts)
        assert len(s.anchors)<=META.max_anchors and len(s.remap.keys)<=META.max_anchors
        assert all(c.probes<=META.probes_per_context for c in s.arbiter.cells.values())
        telemetry=dict(arms=dict(Counter(r["arm"] for r in receipts)),
            probes=sum(r["probe"] for r in receipts),
            reasons=dict(Counter(r["reason"] for r in receipts)),
            remap=dict(Counter(r["remap"] for r in receipts)),
            exploit_by_contrast={str(c):dict(Counter(r["arm"] for r in receipts
                if r["context_contrast"]==c and not r["probe"])) for c in (-1,0,1)},
            contexts=[dict(context=asdict(ctx),visits=cell.visits,probes=cell.probes,
                incumbent=cell.incumbent,risk=cell.risk,
                estimates={k:asdict(v) for k,v in cell.estimates.items()})
                for ctx,cell in s.arbiter.cells.items()],
            mean_protection=statistics.mean(r["protection"] for r in receipts),
            block_arms=[dict(Counter(r["arm"] for r in receipts[i:i+12]))
                         for i in range(0,len(receipts),12)],
            remap_corrupted=sum(r["remap"]=="confirmed_remap" and ep["corrupted"]
                                for r,ep in zip(receipts,episodes)))
    metrics={}
    for typ in ("cue","recurrent"):
        for measure in ("margin","accuracy"):
            k=typ+"_"+measure
            for group in ("A","A_unique","A_shared"):
                metrics[group+"_end_"+k]=points["36"][group][k]
                metrics[group+"_retained_"+k]=points["72"][group][k]
                metrics[group+"_forgetting_"+k]=points["36"][group][k]-points["72"][group][k]
            for group in ("B","B_unique","B_shared"):
                metrics[group+"_end_"+k]=points["72"][group][k]
            metrics["A_curve_"+k]=statistics.mean(points[str(j)]["A"][k] for j in (12,24,36))
            metrics["B_curve_"+k]=statistics.mean(points[str(j)]["B"][k] for j in (48,60,72))
            # Balanced summary combines acquisition, new adaptation and retention.
            # Contradictory shared cues cannot both rank first without task context.
            metrics["balanced_"+k]=statistics.mean((points["36"]["A"][k],
                                          points["72"]["B"][k],points["72"]["A"][k]))
    gain=(points["36"]["A"]["cue_margin"]-points["0"]["A"]["cue_margin"]+
          points["72"]["B"]["cue_margin"]-points["36"]["B"]["cue_margin"])
    metrics["cue_margin_gain_per_proposal_l1"]=gain/max(totals["proposed_mass"],1e-12)
    metrics["cue_margin_gain_per_actual_l1"]=gain/max(totals["actual_l1"],1e-12)
    return dict(seed=seed,regime=regime,mode=mode,points=points,metrics=metrics,
                totals=totals,telemetry=telemetry,receipts=receipts)


def summarize(rows):
    out={}
    for regime in REGIMES:
        groups={mode:[r for r in rows if r["mode"]==mode and r["regime"]==regime] for mode in MODES}
        if not groups["history_budget"]:continue
        out[regime]={}
        for mode,rs in groups.items():
            baseline=groups["history_budget"]
            result={}
            for key in rs[0]["metrics"]:
                x=[r["metrics"][key] for r in rs]
                diff=[a-b["metrics"][key] for a,b in zip(x,baseline)]
                result[key]=dict(mean=statistics.mean(x),paired_mean=statistics.mean(diff),
                     paired_min=min(diff),paired_max=max(diff),
                     paired_positive=sum(v>0 for v in diff),paired_negative=sum(v<0 for v in diff))
            out[regime][mode]=dict(metrics=result,
                mean_totals={key:statistics.mean(r["totals"][key] for r in rs)
                             for key in rs[0]["totals"]})
    return out


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    smoke="--smoke" in sys.argv
    rows=[];fixtures=[]
    for regime in REGIMES[:1] if smoke else REGIMES:
        for seed in SEEDS[:1] if smoke else SEEDS:
            labels,eps=fixture(seed,regime)
            fixtures.append(dict(seed=seed,regime=regime,labels=labels,episodes=eps,
                sha256=hashlib.sha256(json.dumps(eps,sort_keys=True).encode()).hexdigest()))
            for mode in MODES:
                rows.append(experiment(seed,regime,mode,labels,eps))
    print(json.dumps(dict(protocol="wave47-native-measured-metaplasticity-v1",
        smoke=smoke,native_source=NATIVE_SOURCE_SHA256,torch=torch.__version__,
        numpy=np.__version__,platform=platform.platform(),cpu_threads=torch.get_num_threads(),
        seeds=list(SEEDS[:1] if smoke else SEEDS),modes=MODES,
        credit_policy=asdict(POLICY),meta_policy=asdict(META),episodes_per_task=EPISODES,
        fixtures=fixtures,rows=rows,summary=summarize(rows)),allow_nan=False,indent=2))


if __name__=="__main__":
    main()
