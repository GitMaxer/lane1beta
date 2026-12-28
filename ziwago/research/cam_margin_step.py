"""Experimental target-margin normalized native local SLL projector step."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import math
import torch

_SCOPE=ContextVar("cam_margin_step",default=None)

def local_gain(x,e,z,target,native_gain,*,mode,margin=.25,cap=.25):
    """Choose positive scalar along unchanged native CE gradient.

    A single rank-one update changes its own logits by alpha*||x||²*e.
    The minimum scalar meeting all multiclass margin inequalities is exact
    in real arithmetic; native float32 applied logits are measured afterward.
    """
    if (mode not in ("native","normalized","margin") or any(not isinstance(t,torch.Tensor) for t in (x,e,z))
        or x.ndim!=1 or e.ndim!=1 or z.shape!=e.shape or type(target) is not int or not 0<=target<len(z)
        or not bool(torch.isfinite(x).all() and torch.isfinite(e).all() and torch.isfinite(z).all())
        or not math.isfinite(native_gain) or native_gain<0 or not .01<=margin<=1 or not .01<=cap<=1):
        raise ValueError("Bounded native local step geometry")
    s=float(x.double().square().sum());peak=float(e.abs().max())
    native_gain=float(native_gain)
    if mode=="native":return native_gain
    if s==0 or peak==0 or native_gain==0:return 0.
    limit=min(2*native_gain,cap/(s*peak))
    if mode=="normalized":return limit
    cols=torch.arange(len(e),device=e.device)!=target
    slopes=s*(e[target].double()-e[cols].double());gaps=z[target].double()-z[cols].double()
    need=(margin-gaps).clamp_min(0.)
    # For exact CE direction target's error exceeds every competitor. With
    # saturated zero slope an unmet gap must not manufacture unbounded gain.
    if bool(((slopes<=0)&(need>0)).any()):return limit
    need_alpha=float((need/slopes.clamp_min(1e-30)).max())
    return min(limit,need_alpha)

@contextmanager
def margin_step_trial(core,*,mode,anchor_sha256,source_sha256,training_sha256,disposable=False):
    from .cam_stepwise import _identity
    from .cam_fork_credit import _SCOPE as fork
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop;f=fork.get()
    if (disposable is not True or mode not in ("native","normalized","margin")
        or _SCOPE.get() is not None or f is None or f["core"] is not core or f["manifest"]!=training_sha256 or f["policy"].gain!=0.
        or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256 or core.life.training_active or core._evaluation_depth
        or loop.w_projector.device.type!="cpu" or loop.w_projector.dtype!=torch.float32 or loop.w_projector.numel()>1_000_000
        or getattr(loop,"projector_optimizer","sgd")!="sgd" or getattr(loop,"projector_weight_decay",0.)!=0.
        or not getattr(loop,"projector_updates_enabled",True) or getattr(loop,"decoder_axis",None) is not None):
        raise ValueError("Exact bounded native CE margin step scope required")
    require_quiescent_prediction_credit(loop,"native margin step")
    rows=[];s=dict(core=core,loop=loop,fork=f,mode=mode,rows=rows,visited=set())
    t=_SCOPE.set(s);report=dict(mode=mode,rows=rows,start_W=loop.w_projector.tolist())
    try:
        yield report
        expected={(r["pair_index"],r["position"]) for r in f["rows"] if r["updated"]}
        if s["visited"]!=expected or f["pending"] is not None or runtime_source_sha256()!=source_sha256:
            raise RuntimeError("Incomplete native local margin receipts")
        report["end_W_sha256"]=data_sha256(loop.w_projector)
    finally:_SCOPE.reset(t)

def margin_update_if_scoped(loop,read,error,logits,out,gain,*,optimizer,weight_decay):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop:return None
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.cortex.spiking_language import _update_projector
    f=s["fork"];pending=f["pending"]
    if pending is None or pending[0] is not out or not f["admitted"] or not s["core"].life.training_active or optimizer!="sgd" or weight_decay!=0.:
        raise RuntimeError("Actual native local CE margin event required")
    row=pending[1];slot=(row["pair_index"],row["position"]);col=loop.token_to_col[row["target"]]
    if slot in s["visited"] or not row["native_event"] or not row["error_observed"] or data_sha256(logits)!=row["raw_logits_sha256"]:
        raise RuntimeError("Native local source identity mismatch")
    x=read.to(loop.w_projector);e=error.to(loop.w_projector);W=loop.w_projector
    z=x@W;ce=-torch.softmax(z,dim=0);ce[col]+=1.
    if not torch.equal(z,logits) or not torch.equal(ce,e):raise RuntimeError("Exact native CE direction required")
    mode=s["mode"];actual_gain=local_gain(x,e,z,col,gain,mode=mode)
    # Real arithmetic predicts CE monotonic; verify rounded candidate before
    # applying to actual native owner. Only adaptive modes enforce self cap.
    before=W.clone();loss=float(-torch.log_softmax(z,dim=0)[col])
    nominal_gain=actual_gain
    # Finite precision can round a real-arithmetic boundary upward. Try a
    # small safety margin first, then bounded halving; zero is always valid.
    outer=torch.outer(x,e)
    for attempt in range(13):
        candidate=before.clone();candidate.add_(outer,alpha=actual_gain)
        next_logits=x@candidate;next_loss=float(-torch.log_softmax(next_logits,dim=0)[col]);drift=float((next_logits-z).abs().max())
        if mode=="native" or (math.isfinite(next_loss) and drift<=.250001 and next_loss<=loss+1e-6):
            break
        actual_gain=actual_gain*(.999 if attempt==0 else .5) if attempt<11 else 0.
    else:raise RuntimeError("Actual rounded native local margin step exceeded certified self bound")
    raw,applied=_update_projector(W,x,e,actual_gain,optimizer="sgd",weight_decay=0.)
    if not torch.equal(W,candidate):raise RuntimeError("Native local margin update differs from rounded candidate")
    s["visited"].add(slot)
    s["rows"].append(dict(pair_index=slot[0],position=slot[1],tick=row["physical_tick_ids"][-1],target=row["target"],target_col=col,
        actual_read=x.tolist(),actual_error=e.tolist(),native_logits_sha256=row["raw_logits_sha256"],before_loss=loss,after_loss=next_loss,
        self_logit_drift=drift,native_gain=float(gain),nominal_gain=nominal_gain,backtrack_attempts=attempt,actual_gain=actual_gain,gain_multiplier=actual_gain/gain if gain>0 else 0.,
        applied_norm=applied,after_W_sha256=data_sha256(W),actual_nonzero_write=applied>0))
    return raw,applied
