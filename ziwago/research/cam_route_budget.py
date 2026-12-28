"""Experimental target-free routing budget at actual integrated cortical ticks."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch

_SCOPE=ContextVar("cam_route_budget",default=None)

@dataclass(frozen=True)
class RouteCalibration:
    n_columns:int
    threshold:float
    calibration_sha256:str
    source_sha256:str
    sample_count:int

def _uncertainty(logits):
    p=torch.softmax(logits.detach().double(),dim=0)
    # Target-free entropy, normalized by maximum entropy of this owner.
    return float(-(p*torch.log(p.clamp_min(torch.finfo(p.dtype).tiny))).sum()/math.log(p.numel()))

def calibrate_route_budget(rows,*,source_sha256,n_columns,quantile=.5):
    from ziwago.organism.trainer_handoff import data_sha256
    if type(n_columns) is not int or not 3<=n_columns<=64 or not .1<=quantile<=.9:
        raise ValueError("Bounded target-free calibration")
    values=[]
    for r in rows:
        if r["forced"] or r["native_k"]<3:continue
        if r["mode"]!="observe" or r["source_sha256"]!=source_sha256 or len(r["logits"])!=n_columns or r["physical_tick"]<=r["previous_tick"]:
            raise ValueError("Actual observed integrated routing only")
        logits=torch.tensor(r["logits"],dtype=torch.float64)
        if not bool(torch.isfinite(logits).all()) or abs(_uncertainty(logits)-r["entropy"])>1e-12:
            raise ValueError("Actual native scores/entropy differ")
        values.append(r["entropy"])
    if not 8<=len(values)<=16384:raise ValueError("Bounded calibration rows required")
    values.sort()
    q=values[math.floor(quantile*(len(values)-1))]
    return RouteCalibration(n_columns,q,data_sha256(rows),source_sha256,len(values))

@contextmanager
def route_budget_trial(core,*,mode,anchor_sha256,source_sha256,calibration=None,plan=None,disposable=False,max_steps=8192):
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
    owner=core.moe_cortex
    if (mode not in ("observe","low","adaptive","yoked") or disposable is not True or _SCOPE.get() is not None
        or type(owner) is not SparselyGatedCorticalMoE or owner.w_router.device.type!="cpu" or not 3<=owner.n_columns<=64
        or type(max_steps) is not int or not 1<=max_steps<=16384 or _identity(core)!=anchor_sha256
        or runtime_source_sha256()!=source_sha256 or core.life.training_active or core._evaluation_depth
        or (mode=="adaptive")!=(calibration is not None) or (mode=="yoked")!=(plan is not None)):
        raise ValueError("Exact bounded disposable integrated routing scope required")
    require_quiescent_prediction_credit(core.spiking_language_loop,"physical adaptive route budget")
    if mode=="adaptive" and (type(calibration) is not RouteCalibration or calibration.source_sha256!=source_sha256
        or calibration.n_columns!=owner.n_columns or not math.isfinite(calibration.threshold) or not 0<=calibration.threshold<=1+1e-12):
        raise ValueError("Source-pinned route calibration required")
    if mode=="yoked" and (type(plan) is not tuple or not 1<=len(plan)<=max_steps or any(type(k) is not int or not 2<=k<=owner.n_columns for k in plan)):
        raise ValueError("Exact bounded route budget plan required")
    rows=[];scope=dict(core=core,owner=owner,mode=mode,calibration=calibration,plan=plan,used=0,rows=rows,pending=None,
                      max_steps=max_steps,source=source_sha256)
    token=_SCOPE.set(scope)
    try:
        yield rows
        if scope["pending"] is not None or (plan is not None and scope["used"]!=len(plan)):
            raise RuntimeError("Incomplete physical route budget receipt")
        if runtime_source_sha256()!=source_sha256 or core.moe_cortex is not owner:
            raise RuntimeError("Physical route owner/source changed")
    finally:_SCOPE.reset(token)

def route_budget_begin_if_scoped(owner,context,previous_clock_tick,forced_ids):
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner:return
    if (s["core"].moe_cortex is not owner or context is None or s["pending"] is not None or len(s["rows"])>=s["max_steps"]
        or type(context["tick"]) is not int or context["tick"]!=owner.global_clock_tick or context["tick"]<=previous_clock_tick
        or int(s["core"].chemistry.tick)!=context["tick"]):
        raise RuntimeError("Actual physical integrated cortex route required")
    s["pending"]=dict(mode=s["mode"],source_sha256=s["source"],ordinal=len(s["rows"]),physical_tick=context["tick"],
        previous_tick=previous_clock_tick,phase=str(context.get("phase","unknown")),forced=forced_ids is not None,
        forced_ids=list(forced_ids) if forced_ids is not None else None,theta_before=owner.homeostatic_expert_theta.tolist(),
        counts_before=owner.expert_activation_counts.tolist(),routing_steps_before=owner.total_routing_steps,
        atp=context["zone_atp"].tolist(),ado=context["zone_ado"].tolist())

def route_budget_select_if_scoped(owner,raw_logits,k_use,forced_ids):
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner:return k_use
    row=s["pending"]
    if row is None or "native_k" in row or row["forced_ids"]!=(list(forced_ids) if forced_ids is not None else None):
        raise RuntimeError("Physical native route receipt missing; direct calls not budgeted")
    if raw_logits.shape!=(owner.n_columns,) or not bool(torch.isfinite(raw_logits).all()):
        raise RuntimeError("Actual finite native router logits required")
    uncertainty=_uncertainty(raw_logits);k=k_use
    if forced_ids is None and k_use>=3:
        if s["mode"]=="low":k=2
        elif s["mode"]=="adaptive":k=k_use if uncertainty>=s["calibration"].threshold else 2
        elif s["mode"]=="yoked":
            i=s["used"]
            if i>=len(s["plan"]) or s["plan"][i]>k_use:raise RuntimeError("Yoked route budget exceeds native")
            k=s["plan"][i];s["used"]+=1
    row.update(logits=raw_logits.detach().tolist(),entropy=uncertainty,native_k=k_use,chosen_k=k)
    return k

def route_budget_finish_if_scoped(owner,active_ids,gate_weights,zone_spikes):
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner:return
    row=s["pending"]
    if row is None or "chosen_k" not in row or len(active_ids)!=row["chosen_k"] or owner.total_routing_steps!=row["routing_steps_before"]+1:
        raise RuntimeError("Incomplete actual cortical routing")
    delta=owner.expert_activation_counts-torch.tensor(row["counts_before"],dtype=owner.expert_activation_counts.dtype)
    actual=[i for i in range(owner.n_columns) if delta[i]==1]
    if set(actual)!=set(active_ids) or int(delta.sum())!=len(active_ids):
        raise RuntimeError("Actual native expert activation counts mismatch")
    if row["forced"] and set(row["forced_ids"])!=set(active_ids):raise RuntimeError("Native forced route modified")
    row.update(active_ids=list(active_ids),gates=gate_weights.tolist(),theta_after=owner.homeostatic_expert_theta.tolist(),
               actual_experts=len(actual),actual_active_neurons=len(actual)*owner.neurons_per_column,
               zone_spikes=zone_spikes.detach().reshape(owner.n_columns,-1).sum(dim=1).tolist())
    row["cortex_complete"]=True

def route_budget_life_finish_if_scoped(core,out,load):
    s=_SCOPE.get()
    if s is None or s["core"] is not core:return
    row=s["pending"]
    if (row is None or not row.get("cortex_complete") or row["physical_tick"]!=int(core.chemistry.tick)
        or out.active_expert_ids!=row["active_ids"] or out.active_neurons_this_tick!=row["actual_active_neurons"]
        or type(load) is not list or len(load)!=s["owner"].n_columns
        or any(not math.isfinite(x) or x<0 for x in load) or core.life.previous_load.tolist()!=load
        or core.life.previous_load_tick!=row["physical_tick"]):
        raise RuntimeError("Actual Life cortical load receipt required")
    row["measured_load"]=list(load)
    s["rows"].append(row);s["pending"]=None
