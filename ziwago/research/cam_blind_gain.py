"""Experimental history-blind native CE attenuation control.

Frozen development-only scalar schedule. No historical bank access, lookup,
features, target labels or future event count for gain selection.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import math,torch
_SCOPE=ContextVar("cam_blind_gain",default=None)

def shuffled_ratios(ratios,seed):
    import random
    if type(ratios) is not tuple or not 1<=len(ratios)<=1024 or any(type(r) not in (int,float) or not math.isfinite(r) or not 0<=r<=1 for r in ratios) or type(seed) is not int:
        raise ValueError("Bounded locked donor scalar ratios")
    r=list(ratios);random.Random(seed).shuffle(r);return tuple(r)

@contextmanager
def blind_gain_trial(core,*,mode,ratios,constant,donor_sha256,anchor_sha256,source_sha256,training_sha256,disposable=False):
    from .cam_stepwise import _identity
    from .cam_fork_credit import _SCOPE as fork
    from .cam_historic_margin import _SCOPE as historic
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop;f=fork.get()
    if (mode not in ("blind_const","blind_shuffle") or disposable is not True or _SCOPE.get() is not None or historic.get() is not None
        or type(ratios) is not tuple or not 1<=len(ratios)<=1024 or any(type(r) not in (int,float) or not math.isfinite(r) or not 0<=r<=1 for r in ratios)
        or type(constant) not in (int,float) or not math.isfinite(constant) or not 0<=constant<=1
        or type(donor_sha256) is not str or len(donor_sha256)!=64 or f is None or f["core"] is not core or f["manifest"]!=training_sha256 or f["policy"].gain!=0.
        or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256 or core.life.training_active or core._evaluation_depth
        or loop.w_projector.device.type!="cpu" or loop.w_projector.dtype!=torch.float32 or loop.w_projector.numel()>1_000_000
        or getattr(loop,"projector_optimizer","sgd")!="sgd" or getattr(loop,"projector_weight_decay",0.)!=0.
        or not getattr(loop,"projector_updates_enabled",True) or getattr(loop,"decoder_axis",None) is not None):
        raise ValueError("Exact explicit frozen history-blind native CE control")
    require_quiescent_prediction_credit(loop,"history-blind control")
    rows=[];report=dict(mode=mode,rows=rows,start_W=loop.w_projector.tolist(),ratios=ratios,constant=float(constant),donor_sha256=donor_sha256)
    s=dict(core=core,loop=loop,fork=f,mode=mode,rows=rows,visited=set(),ratios=ratios,constant=float(constant))
    tok=_SCOPE.set(s)
    try:
        yield report
        expected={(r["pair_index"],r["position"]) for r in f["rows"] if r["updated"]}
        if s["visited"]!=expected or f["pending"] is not None or runtime_source_sha256()!=source_sha256:raise RuntimeError("Incomplete history-blind source receipts")
        report.update(end_W_sha256=data_sha256(loop.w_projector))
    finally:_SCOPE.reset(tok)

def blind_update_if_scoped(loop,read,error,logits,out,gain,*,optimizer,weight_decay):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop:return None
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.cortex.spiking_language import _update_projector
    f=s["fork"];pending=f["pending"]
    if pending is None or pending[0] is not out or not f["admitted"] or not s["core"].life.training_active or optimizer!="sgd" or weight_decay!=0.:
        raise RuntimeError("Actual native CE history-blind source")
    row=pending[1];slot=(row["pair_index"],row["position"]);col=loop.token_to_col[row["target"]]
    if slot in s["visited"] or not row["native_event"] or not row["error_observed"] or data_sha256(logits)!=row["raw_logits_sha256"]:raise RuntimeError("Actual native CE event receipt")
    W=loop.w_projector;x=read.to(W);e=error.to(W);z=x@W;ce=-torch.softmax(z,dim=0);ce[col]+=1.
    if not torch.equal(z,logits) or not torch.equal(e,ce) or not math.isfinite(gain) or gain<0:raise RuntimeError("Actual native CE direction")
    ordinal=len(s["rows"]);ratio=s["constant"] if s["mode"]=="blind_const" else s["ratios"][ordinal%len(s["ratios"])]
    a=gain*ratio;before=W.clone();preview=before.clone().add_(torch.outer(x,e),alpha=a)
    raw,applied=_update_projector(W,x,e,a,optimizer="sgd",weight_decay=0.)
    if not torch.equal(W,preview):raise RuntimeError("Rounded history-blind native CE write differs")
    s["visited"].add(slot);s["rows"].append(dict(pair_index=slot[0],position=slot[1],tick=row["physical_tick_ids"][-1],target=row["target"],target_col=col,
        actual_read=x.tolist(),actual_error=e.tolist(),native_logits_sha256=row["raw_logits_sha256"],ordinal=ordinal,ratio=ratio,native_gain=float(gain),actual_gain=a,
        applied_norm=applied,after_W_sha256=data_sha256(W)))
    return raw,applied
