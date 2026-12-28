"""Experimental event-bound factorized fast/slow projector metaplasticity.

Only actual local projector updates after native transpose credit. No saved
whole gradients, task labels or external model; four local vectors retain
activity and target-column history. Default native update unchanged.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch

_SCOPE=ContextVar("cam_meta_projector",default=None)
_FORMAT="cam.factorized-meta.v1"


@dataclass(frozen=True)
class MetaPolicy:
    mode:str="observe"
    strength:float=4.
    fast_tau:float=32.
    slow_tau:float=256.
    def __post_init__(self):
        if (self.mode not in ("observe","factorized","uniform","column")
            or any(type(v) not in (int,float) or not math.isfinite(v) for v in (self.strength,self.fast_tau,self.slow_tau))
            or not 0<=self.strength<=32 or not 0<self.fast_tau<self.slow_tau<=4096):
            raise ValueError("Invalid bounded metaplastic projector policy")


def _make_state(loop,policy):
    return dict(format=_FORMAT,token_ids=list(loop.token_ids),fast_tau=float(policy.fast_tau),slow_tau=float(policy.slow_tau),
        feature_fast=torch.zeros(loop.w_projector.shape[0],dtype=torch.float32),feature_slow=torch.zeros(loop.w_projector.shape[0],dtype=torch.float32),
        token_fast=torch.zeros(loop.w_projector.shape[1],dtype=torch.float32),token_slow=torch.zeros(loop.w_projector.shape[1],dtype=torch.float32),
        count=0,last_tick=None)


def _check_state(state,loop,policy):
    if (type(state) is not dict or set(state)!={"format","token_ids","fast_tau","slow_tau",
         "feature_fast","feature_slow","token_fast","token_slow","count","last_tick"}
        or state["format"]!=_FORMAT or state["token_ids"]!=list(loop.token_ids)
        or state["fast_tau"]!=float(policy.fast_tau) or state["slow_tau"]!=float(policy.slow_tau)
        or type(state["count"]) is not int or state["count"]<0
        or (state["count"]==0)!=(state["last_tick"] is None)
        or state["last_tick"] is not None and (type(state["last_tick"]) is not int or state["last_tick"]<0)):
        raise ValueError("Exact metaplasticity state geometry required")
    for k,n in (("feature_fast",loop.w_projector.shape[0]),("feature_slow",loop.w_projector.shape[0]),
                ("token_fast",loop.w_projector.shape[1]),("token_slow",loop.w_projector.shape[1])):
        x=state[k]
        if (type(x) is not torch.Tensor or x.device.type!="cpu" or x.dtype!=torch.float32 or tuple(x.shape)!=(n,)
            or not bool(torch.isfinite(x).all()) or bool(((x<0)|(x>1)).any())):
            raise ValueError("Invalid local metaplasticity vector")


def _relative(value):
    peak=float(value.max()) if value.numel() else 0.
    return value/peak if peak>1e-12 else torch.zeros_like(value)


def meta_proposal(x,error,feature_slow,token_slow,gain,policy):
    """Actual rank-one local proposal; no additional dense persistent state."""
    native=torch.outer(x,error)*gain
    pre=_relative(feature_slow);post=_relative(token_slow)
    if policy.mode=="column":pre=torch.ones_like(pre)
    protection=pre[:,None]*post[None,:]
    availability=1./(1.+policy.strength*protection)
    # Positive teacher credit is not suppressed: old token re-learning can
    # occur. Negative competitor credit is damped by prior observed stability.
    gate=torch.where(error[None,:]<0,availability,torch.ones_like(availability))
    targeted=native*gate
    native_norm=float(native.norm());targeted_norm=float(targeted.norm())
    # Uniform control receives identical total requested norm on the same
    # event and local state, not the structured availability geometry.
    scale=min(1.,targeted_norm/native_norm) if native_norm>0 else 0.
    proposal=native if policy.mode=="observe" else native*scale if policy.mode=="uniform" else targeted
    return proposal,dict(native_requested_norm=native_norm,structured_requested_norm=targeted_norm,
        uniform_scale=scale,requested_norm=float(proposal.norm()),gate_min=float(gate.min()),
        gate_mean=float(gate.mean()),feature_slow_peak=float(feature_slow.max()),token_slow_peak=float(token_slow.max()))


def update_meta_state(state,x,target_col,tick,policy):
    prev=state["last_tick"];dt=1 if prev is None else tick-prev
    if dt<=0:raise RuntimeError("Metaplasticity requires increasing actual physical event clocks")
    f=math.exp(-dt/policy.fast_tau);s=math.exp(-dt/policy.slow_tau)
    pre=x.detach().float().square();pre=_relative(pre)
    post=torch.zeros_like(state["token_fast"]);post[target_col]=1.
    for prefix,obs in (("feature",pre),("token",post)):
        fast=state[prefix+"_fast"];slow=state[prefix+"_slow"]
        fast.mul_(f).add_(obs,alpha=1.-f).clamp_(0.,1.)
        slow.mul_(s).add_(fast,alpha=1.-s).clamp_(0.,1.)
    state["count"]+=1;state["last_tick"]=tick
    return dict(elapsed_ticks=dt,fast_decay=f,slow_decay=s)


@contextmanager
def meta_projector_trial(core,*,policy,train_pairs,training_sha256,anchor_sha256,source_sha256,disposable=False):
    from .cam_fork_credit import _SCOPE as fork
    from .cam_axis_credit import _SCOPE as axis
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    f=fork.get();loop=core.spiking_language_loop;W=loop.w_projector
    if (type(policy) is not MetaPolicy or disposable is not True or _SCOPE.get() is not None or axis.get() is not None
        or f is None or f["core"] is not core or f["manifest"]!=training_sha256
        or f["declared_pairs"]!=data_sha256([p.__dict__ for p in train_pairs])
        or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256
        or core._evaluation_depth or core.life.training_active or W.device.type!="cpu" or W.dtype!=torch.float32
        or W.ndim!=2 or not 1<=W.numel()<=1_000_000 or not getattr(loop,"projector_updates_enabled",True)
        or getattr(loop,"projector_optimizer","sgd")!="sgd" or getattr(loop,"projector_weight_decay",0.)!=0.):
        raise ValueError("Exact disposable local meta-projector training scope required")
    require_quiescent_prediction_credit(loop,"meta-projector trial")
    state=getattr(loop,"cam_meta_projector",None)
    if state is None:
        if policy.mode!="observe":raise ValueError("Metaplastic gate requires actual observed prior history")
        state=_make_state(loop,policy);loop.cam_meta_projector=state
    _check_state(state,loop,policy)
    rows=[];visited=set();start_count=state["count"];start_sha=data_sha256(state)
    token=_SCOPE.set(dict(core=core,loop=loop,fork=f,policy=policy,state=state,rows=rows,visited=visited))
    summary=dict(mode=policy.mode,rows=rows,start_count=start_count,start_sha256=start_sha,
                 policy=dict(mode=policy.mode,strength=policy.strength,fast_tau=policy.fast_tau,slow_tau=policy.slow_tau),
                 start_state={k:v.tolist() if isinstance(v,torch.Tensor) else v for k,v in state.items()},
                 start_projector=W.detach().tolist(),start_projector_sha256=data_sha256(W),
                 resident_trace_bytes=sum(v.numel()*v.element_size() for v in state.values() if isinstance(v,torch.Tensor)))
    try:
        yield summary
        require_quiescent_prediction_credit(loop,"meta-projector completion")
        if (visited!={(r["pair_index"],r["position"]) for r in f["rows"] if r["updated"]}
            or f["pending"] is not None or not f["admitted"] or runtime_source_sha256()!=source_sha256
            or state["count"]-start_count!=len(rows)):raise RuntimeError("Incomplete native local meta-projector receipts")
        summary.update(end_count=state["count"],end_sha256=data_sha256(state),end_projector_sha256=data_sha256(loop.w_projector))
    finally:_SCOPE.reset(token)


def meta_update_if_scoped(loop,read,error,logits,out,gain,*,optimizer,weight_decay):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop:return None
    from .cam_axis_credit import _SCOPE as axis
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.cortex.spiking_language import _update_projector
    f=s["fork"];pending=f["pending"];state=s["state"];policy=s["policy"]
    if (pending is None or pending[0] is not out or not f["admitted"] or not s["core"].life.training_active
        or s["core"]._evaluation_depth or optimizer!="sgd" or weight_decay!=0. or axis.get() is not None
        or getattr(loop,"cam_meta_projector",None) is not state):
        raise RuntimeError("Meta-projector update outside owned native credit")
    row=pending[1];slot=(row["pair_index"],row["position"])
    if (slot in s["visited"] or not row["error_observed"] or not row["native_event"]
        or data_sha256(logits)!=row["raw_logits_sha256"]):
        raise RuntimeError("Meta-projector native forward identity mismatch")
    _check_state(state,loop,policy)
    x=read.to(loop.w_projector);e=error.to(loop.w_projector)
    tick=int(row["physical_tick_ids"][-1]);col=loop.token_to_col[row["target"]]
    if state["last_tick"] is not None and tick<=state["last_tick"]:raise RuntimeError("Nonmonotone native meta tick")
    if (x.ndim!=1 or e.ndim!=1 or x.shape[0]!=loop.w_projector.shape[0] or e.shape[0]!=loop.w_projector.shape[1]
        or not bool(torch.isfinite(x).all() and torch.isfinite(e).all()) or not math.isfinite(gain) or gain<0):
        raise ValueError("Invalid native local metaplastic proposal")
    before=loop.w_projector.detach().clone();before_state=data_sha256(state)
    proposal,receipt=meta_proposal(x,e,state["feature_slow"],state["token_slow"],gain,policy)
    if policy.mode=="observe":
        # Identical native multiply/add order and measured rounding.
        raw,applied=_update_projector(loop.w_projector,x,e,gain,optimizer="sgd",weight_decay=0.)
    else:
        loop.w_projector.add_(proposal)
        raw=float(proposal.norm());applied=float((loop.w_projector-before).norm())
    if not bool(torch.isfinite(loop.w_projector).all()) or applied>receipt["native_requested_norm"]+2e-6:
        raise RuntimeError("Meta-projector exceeded actual native step budget")
    decay=update_meta_state(state,x,col,tick,policy)
    s["visited"].add(slot)
    receipt.update(**decay,pair_index=slot[0],position=slot[1],physical_tick=tick,target=row["target"],
        prior_state_sha256=before_state,post_state_sha256=data_sha256(state),native_logits_sha256=row["raw_logits_sha256"],
        actual_applied_norm=applied,applied_mode=policy.mode,read_sha256=data_sha256(x),error_sha256=data_sha256(e),
        state_count=state["count"],target_col=col,gain=float(gain),
        actual_read=x.detach().tolist(),actual_error=e.detach().tolist(),projector_after_sha256=data_sha256(loop.w_projector))
    s["rows"].append(receipt)
    return raw,applied
