"""Experimental native eventful SLL projector mistake/retained-mistake gate.

Teacher target is used only at its actual supervised receipt. No model-side
target lookup at inference; other native local credit receivers remain active.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import copy
import torch

_SCOPE=ContextVar("cam_mistake_projector",default=None)
_FORMAT="cam.mistake-projector.v1"
_MAX=512


@dataclass(frozen=True)
class MistakePolicy:
    mode:str="observe"
    confidence_margin:float=.20
    trace_tau:float=512.
    trace_threshold:float=.25
    def __post_init__(self):
        if (self.mode not in ("observe","mistake_only","memorized","yoked_sham")
            or any(type(v) not in (int,float) or not math.isfinite(v) for v in (self.confidence_margin,self.trace_tau,self.trace_threshold))
            or not 0<=self.confidence_margin<=2 or not 1<=self.trace_tau<=4096 or not 0<=self.trace_threshold<=1):
            raise ValueError("Invalid local mistake gate")


def context_keys(train_pairs,plan):
    from ziwago.organism.trainer_handoff import data_sha256
    result={};targets={}
    for slot,(prefix,target,*_) in plan.items():
        key=data_sha256([list(train_pairs[slot[0]].stimulus_ids),list(prefix)])
        result[slot]=key;targets.setdefault(key,set()).add(target)
    return result,{key for key,v in targets.items() if len(v)>1}


def gate_decision(logits,target,prior_trace,contested,policy):
    if (logits.ndim!=1 or logits.numel()<2 or not bool(torch.isfinite(logits).all())
        or type(target) is not int or not 0<=target<logits.numel() or not 0<=prior_trace<=1):
        raise ValueError("Invalid actual native mistake observation")
    other=logits.detach().double().clone();other[target]=-torch.inf
    margin=float(logits[target].double()-other.max());wrong=bool(int(logits.argmax())!=target)
    uncertain=margin<policy.confidence_margin
    immediate=wrong or uncertain or contested
    return dict(margin=margin,wrong=wrong,uncertain=uncertain,contested=bool(contested),
                prior_trace=prior_trace,immediate_update=immediate,memorized_update=immediate or prior_trace>policy.trace_threshold)


def _check_state(state,policy):
    if (type(state) is not dict or set(state)!={"format","trace_tau","entries","last_tick","observations"}
        or state["format"]!=_FORMAT or state["trace_tau"]!=float(policy.trace_tau) or type(state["entries"]) is not dict
        or len(state["entries"])>_MAX or type(state["observations"]) is not int or state["observations"]<0
        or (state["observations"]==0)!=(state["last_tick"] is None)):
        raise ValueError("Invalid bounded native mistake state")
    if state["last_tick"] is not None and (type(state["last_tick"]) is not int or state["last_tick"]<0):
        raise ValueError("Invalid native mistake clock")
    for k,v in state["entries"].items():
        if (type(k) is not str or len(k)!=64 or type(v) is not dict or set(v)!={"trace","tick","seen","mistakes"}
            or type(v["trace"]) not in (int,float) or not 0<=v["trace"]<=1 or not math.isfinite(v["trace"])
            or type(v["tick"]) is not int or not 0<=v["tick"]<=state["last_tick"]
            or type(v["seen"]) is not int or type(v["mistakes"]) is not int or not 0<=v["mistakes"]<=v["seen"]):
            raise ValueError("Malformed native mistake history")


@contextmanager
def mistake_projector_trial(core,*,policy,train_pairs,training_sha256,anchor_sha256,source_sha256,disposable=False,sham_skip=None):
    from .cam_fork_credit import _SCOPE as fork
    from .cam_axis_credit import _SCOPE as axis
    from .cam_meta_projector import _SCOPE as meta
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    f=fork.get();loop=core.spiking_language_loop
    if (type(policy) is not MistakePolicy or disposable is not True or any(x.get() is not None for x in (_SCOPE,axis,meta))
        or f is None or f["core"] is not core or f["manifest"]!=training_sha256
        or f["declared_pairs"]!=data_sha256([p.__dict__ for p in train_pairs])
        or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256 or core._evaluation_depth or core.life.training_active
        or loop.w_projector.device.type!="cpu" or loop.w_projector.dtype!=torch.float32 or not 1<=loop.w_projector.numel()<=1_000_000
        or not getattr(loop,"projector_updates_enabled",True) or getattr(loop,"projector_optimizer","sgd")!="sgd"
        or getattr(loop,"projector_weight_decay",0.)!=0.):
        raise ValueError("Explicit exact disposable native mistake scope required")
    require_quiescent_prediction_credit(loop,"mistake projector trial")
    keys,contested=context_keys(train_pairs,f["plan"])
    if policy.mode=="yoked_sham":
        if type(sham_skip) is not frozenset or not sham_skip<=set(keys):raise ValueError("Exact predeclared sham slots required")
    elif sham_skip is not None:raise ValueError("Sham plan only for sham mode")
    state=getattr(loop,"cam_mistake_ledger",None)
    if state is None:
        if policy.mode!="observe":raise ValueError("Observe actual prior history first")
        state=dict(format=_FORMAT,trace_tau=float(policy.trace_tau),entries={},last_tick=None,observations=0)
        loop.cam_mistake_ledger=state
    _check_state(state,policy)
    if len(set(state["entries"])|set(keys.values()))>_MAX:raise ValueError("Bounded native context mistake budget")
    report=[];visited=set();start_count=state["observations"]
    summary=dict(mode=policy.mode,policy=dict(confidence_margin=policy.confidence_margin,trace_tau=policy.trace_tau,trace_threshold=policy.trace_threshold),
        rows=report,start_count=start_count,start_sha256=data_sha256(state),sham_skip=sorted(sham_skip or []),
        start_state=copy.deepcopy(state),start_projector=loop.w_projector.detach().tolist(),start_projector_sha256=data_sha256(loop.w_projector))
    t=_SCOPE.set(dict(core=core,loop=loop,fork=f,policy=policy,keys=keys,contested=contested,state=state,report=report,visited=visited,sham_skip=sham_skip))
    try:
        yield summary
        require_quiescent_prediction_credit(loop,"mistake projector completion")
        if (visited!={(r["pair_index"],r["position"]) for r in f["rows"] if r["updated"]}
            or f["pending"] is not None or not f["admitted"] or runtime_source_sha256()!=source_sha256
            or state["observations"]-start_count!=len(report)):raise RuntimeError("Incomplete real native mistake gate receipts")
        summary.update(end_count=state["observations"],end_sha256=data_sha256(state),
                       retained_contexts=len(state["entries"]),skipped=sum(not r["actual_projector_write"] for r in report),end_projector_sha256=data_sha256(loop.w_projector))
    finally:_SCOPE.reset(t)


def mistake_update_if_scoped(loop,read,error,logits,out,gain,*,optimizer,weight_decay):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop:return None
    from .cam_axis_credit import _SCOPE as axis
    from .cam_meta_projector import _SCOPE as meta
    from ziwago.cortex.spiking_language import _update_projector
    from ziwago.organism.trainer_handoff import data_sha256
    f=s["fork"];pending=f["pending"];state=s["state"];policy=s["policy"]
    if (pending is None or pending[0] is not out or not f["admitted"] or not s["core"].life.training_active or s["core"]._evaluation_depth
        or optimizer!="sgd" or weight_decay!=0. or axis.get() is not None or meta.get() is not None
        or getattr(loop,"cam_mistake_ledger",None) is not state):
        raise RuntimeError("Mistake gate outside actual native event receipt")
    row=pending[1];slot=(row["pair_index"],row["position"])
    if (slot in s["visited"] or not row["error_observed"] or not row["native_event"]
        or data_sha256(logits)!=row["raw_logits_sha256"]):raise RuntimeError("Native mistake target-forward mismatch")
    key=s["keys"][slot];tick=int(row["physical_tick_ids"][-1]);col=loop.token_to_col[row["target"]]
    if state["last_tick"] is not None and tick<=state["last_tick"]:raise RuntimeError("Nonmonotone native mistake event")
    entry=state["entries"].get(key);prior=0. if entry is None else entry["trace"]*math.exp(-(tick-entry["tick"])/policy.trace_tau)
    decision=gate_decision(logits,col,prior,key in s["contested"],policy)
    from .cam_projector_replay import capture_actual_event_if_scoped,finish_event_capture_if_scoped
    capture_actual_event_if_scoped(loop,read,logits,out,slot,row,key)
    apply=(True if policy.mode=="observe" else decision["immediate_update"] if policy.mode=="mistake_only"
           else decision["memorized_update"] if policy.mode=="memorized" else slot not in s["sham_skip"])
    if apply:
        request,applied=_update_projector(loop.w_projector,read,error,gain,optimizer="sgd",weight_decay=0.)
    else:request=applied=0.
    finish_event_capture_if_scoped(loop,slot,applied=apply,applied_norm=applied)
    state["entries"][key]=dict(trace=max(prior,float(decision["wrong"])),tick=tick,
                             seen=(0 if entry is None else entry["seen"])+1,
                             mistakes=(0 if entry is None else entry["mistakes"])+int(decision["wrong"]))
    state["last_tick"]=tick;state["observations"]+=1;s["visited"].add(slot)
    s["report"].append(dict(**decision,pair_index=slot[0],position=slot[1],target=row["target"],target_col=col,native_tick=tick,
        context_key=key,trace_after=state["entries"][key]["trace"],actual_projector_write=apply,
        requested_norm=request,actual_applied_norm=applied,raw_logits_sha256=row["raw_logits_sha256"],
        actual_logits=logits.detach().tolist(),actual_error=error.detach().tolist(),actual_read=read.detach().tolist(),gain=float(gain),
        after_projector_sha256=data_sha256(loop.w_projector),state_sha256=data_sha256(state)))
    return request,applied
