"""Experimental native RMSProp effective-direction local gain certificate."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import math
import torch
from .cam_margin_step import local_gain

_SCOPE=ContextVar("cam_rms_margin",default=None)

def predict_rms(x,e,state,*,decay,eps):
    if (type(x) is not torch.Tensor or type(e) is not torch.Tensor or type(state) is not torch.Tensor
        or x.dtype!=torch.float32 or e.dtype!=torch.float32 or state.dtype!=torch.float32 or x.ndim!=1 or e.ndim!=1
        or state.shape!=e.shape or not 0<=decay<1 or not 0<eps<=1 or not bool(torch.isfinite(x).all() and torch.isfinite(e).all() and torch.isfinite(state).all())
        or bool((state<0).any())):raise ValueError("Bounded native RMS effective local geometry")
    c=(x.square().sum()/max(1.,float(x.numel())))*e.square()
    nxt=state.clone().mul_(decay).add_(c.to(state),alpha=1.-decay)
    return nxt,e/(nxt.to(e).sqrt()+eps)

@contextmanager
def rms_margin_trial(core,*,mode,anchor_sha256,source_sha256,training_sha256,disposable=False):
    from .cam_stepwise import _identity
    from .cam_fork_credit import _SCOPE as fork
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop;f=fork.get();opt=getattr(loop,"projector_optimizer","sgd")
    if (disposable is not True or mode not in ("native_sgd","native_rms","rms_normalized","rms_margin")
        or opt!=("sgd" if mode=="native_sgd" else "rmsprop") or _SCOPE.get() is not None
        or f is None or f["core"] is not core or f["manifest"]!=training_sha256 or f["policy"].gain!=0.
        or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256 or core.life.training_active or core._evaluation_depth
        or loop.w_projector.device.type!="cpu" or loop.w_projector.dtype!=torch.float32 or loop.w_projector.numel()>1_000_000
        or getattr(loop,"projector_weight_decay",0.)!=0. or not getattr(loop,"projector_updates_enabled",True) or getattr(loop,"decoder_axis",None) is not None):
        raise ValueError("Exact bounded native RMS local margin scope")
    require_quiescent_prediction_credit(loop,"native RMS local margin")
    rows=[];s=dict(core=core,loop=loop,fork=f,mode=mode,rows=rows,visited=set())
    state=getattr(loop,"_projector_rms_state",None)
    r=dict(mode=mode,rows=rows,start_W=loop.w_projector.tolist(),start_rms=state.tolist() if torch.is_tensor(state) else None)
    token=_SCOPE.set(s)
    try:
        yield r
        expected={(v["pair_index"],v["position"]) for v in f["rows"] if v["updated"]}
        if s["visited"]!=expected or f["pending"] is not None or runtime_source_sha256()!=source_sha256:raise RuntimeError("Missing native RMS receipts")
        state=getattr(loop,"_projector_rms_state",None)
        r.update(end_W_sha256=data_sha256(loop.w_projector),end_rms_sha256=data_sha256(state) if torch.is_tensor(state) else None)
    finally:_SCOPE.reset(token)

def rms_margin_update_if_scoped(loop,read,error,logits,out,gain,*,optimizer,weight_decay):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop:return None
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.cortex.spiking_language import _update_projector
    f=s["fork"];pending=f["pending"];mode=s["mode"]
    if pending is None or pending[0] is not out or not f["admitted"] or not s["core"].life.training_active or optimizer!=("sgd" if mode=="native_sgd" else "rmsprop") or weight_decay!=0.:
        raise RuntimeError("Actual native RMS margin event required")
    row=pending[1];slot=(row["pair_index"],row["position"]);col=loop.token_to_col[row["target"]]
    if slot in s["visited"] or not row["native_event"] or not row["error_observed"] or data_sha256(logits)!=row["raw_logits_sha256"]:
        raise RuntimeError("Native local RMS source identity mismatch")
    W=loop.w_projector;x=read.to(W);e=error.to(W);z=x@W;ce=-torch.softmax(z,dim=0);ce[col]+=1.
    if not torch.equal(z,logits) or not torch.equal(ce,e):raise RuntimeError("Exact native CE required")
    state=getattr(loop,"_projector_rms_state",None);decay=float(getattr(loop,"projector_rms_decay",.99));eps=float(getattr(loop,"projector_rms_eps",1e-4))
    prior=state.clone() if optimizer=="rmsprop" else None
    predicted,e_eff=predict_rms(x,e,prior,decay=decay,eps=eps) if prior is not None else (None,e)
    nominal=local_gain(x,e_eff,z,col,gain,mode={"native_sgd":"native","native_rms":"native","rms_normalized":"normalized","rms_margin":"margin"}[mode])
    a=nominal;before=W.clone();loss=float(-torch.log_softmax(z,dim=0)[col]);outer=torch.outer(x,e_eff)
    for attempt in range(13):
        candidate=before.clone();candidate.add_(outer,alpha=a)
        after=x@candidate;al=float(-torch.log_softmax(after,dim=0)[col]);drift=float((after-z).abs().max())
        if mode.startswith("native") or (math.isfinite(al) and drift<=.250001 and al<=loss+1e-6):break
        a=a*(.999 if attempt==0 else .5) if attempt<11 else 0.
    else:raise RuntimeError("Rounded RMS local certificate failed")
    raw,applied=_update_projector(W,x,e,a,optimizer=optimizer,weight_decay=0.,rms_state=state,rms_decay=decay,rms_eps=eps)
    if not torch.equal(W,candidate) or (predicted is not None and not torch.equal(state,predicted)):raise RuntimeError("Native RMS write and state mismatch")
    s["visited"].add(slot)
    s["rows"].append(dict(pair_index=slot[0],position=slot[1],tick=row["physical_tick_ids"][-1],target=row["target"],target_col=col,
        actual_read=x.tolist(),actual_error=e.tolist(),native_logits_sha256=row["raw_logits_sha256"],rms_decay=decay,rms_eps=eps,
        prior_rms_sha256=data_sha256(prior) if prior is not None else None,after_rms_sha256=data_sha256(state) if predicted is not None else None,
        effective_error=e_eff.tolist(),native_gain=float(gain),nominal_gain=nominal,actual_gain=a,backtracks=attempt,
        before_loss=loss,after_loss=al,self_logit_drift=drift,applied_norm=applied,after_W_sha256=data_sha256(W)))
    return raw,applied
