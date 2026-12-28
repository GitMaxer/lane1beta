"""Experimental fixed observed historical feature margin protection for native rank-one CE."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import math,random
import torch

_SCOPE=ContextVar("cam_historic_margin",default=None)

def historical_gaps(X,W,targets):
    logits=torch.stack([x@W for x in X])
    return logits.gather(1,targets[:,None])-logits

def exact_interval_cap(X,x,error,gaps,targets,floor,gain):
    # Every old target vs competitor margin is affine in scalar gain.
    slope=(X.double()@x.double())[:,None]*(error.double()[targets,None]-error.double()[None,:])
    other=torch.arange(error.numel())[None,:]!=targets[:,None]
    negative=other & (slope<0)
    if not bool(negative.any()):return float(gain)
    slack=(gaps.double()-floor[:,None]).clamp_min(0.)
    return min(float(gain),float((slack[negative]/(-slope[negative])).min()))

@contextmanager
def historical_margin_trial(core,*,mode,anchor_sha256,source_sha256,training_sha256,bank_sha256,seed,disposable=False,budget=8):
    from .cam_stepwise import _identity
    from .cam_fork_credit import _SCOPE as fork
    from .cam_replay_codec import resolve_event_bank
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop;f=fork.get()
    if (mode not in ("native","random","vulnerable","all") or disposable is not True or _SCOPE.get() is not None
        or f is None or f["core"] is not core or f["manifest"]!=training_sha256 or f["policy"].gain!=0.
        or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256 or core.life.training_active or core._evaluation_depth
        or loop.w_projector.device.type!="cpu" or loop.w_projector.dtype!=torch.float32 or loop.w_projector.numel()>1_000_000
        or getattr(loop,"projector_optimizer","sgd")!="sgd" or getattr(loop,"projector_weight_decay",0.)!=0.
        or not getattr(loop,"projector_updates_enabled",True) or getattr(loop,"decoder_axis",None) is not None
        or type(budget) is not int or not 1<=budget<=32 or type(seed) is not int):
        raise ValueError("Exact historical native margin scope required")
    require_quiescent_prediction_credit(loop,"native historical margin")
    bank=resolve_event_bank(loop,source_sha256,loop.cam_event_replay_bank,bank_sha256)
    if not 1<=len(bank)<=128 or bank[-1]["tick_ids"][-1]>int(core.chemistry.tick):raise ValueError("Historical actual event bound")
    X=torch.stack([e["feature"] for e in bank]);y=torch.tensor([loop.token_to_col[e["target"]] for e in bank],dtype=torch.long)
    W=loop.w_projector
    margins=historical_gaps(X,W,y).masked_fill(torch.arange(W.shape[1])[None,:]==y[:,None],float("inf")).min(dim=1).values
    eligible=[i for i in range(len(X)) if float(margins[i])>1e-5]
    if mode=="native":ids=[]
    elif mode=="all":ids=eligible
    elif mode=="random":ids=sorted(random.Random(seed).sample(eligible,min(len(eligible),budget)))
    else:ids=sorted(sorted(eligible,key=lambda i:(float(margins[i]),i))[:budget])
    Xs=X[ids];ys=y[ids];floor=(margins[ids]-.10).clamp_min(0.)
    report=dict(mode=mode,seed=seed,eligible=eligible,selected=ids,target_cols=y.tolist(),initial_margins=margins.tolist(),floors=floor.tolist(),rows=[],
        historical_bank=[dict(**{k:v for k,v in e.items() if k!="feature"},feature=e["feature"].tolist()) for e in bank],
        start_W=W.tolist(),bank_sha256=bank_sha256)
    st=dict(core=core,loop=loop,fork=f,report=report,X=Xs,y=ys,floor=floor,visited=set())
    t=_SCOPE.set(st)
    try:
        yield report
        expected={(r["pair_index"],r["position"]) for r in f["rows"] if r["updated"]}
        if st["visited"]!=expected or f["pending"] is not None or runtime_source_sha256()!=source_sha256 or data_sha256(loop.cam_event_replay_bank)!=bank_sha256:
            raise RuntimeError("Historical margin native source or event mismatch")
        end=historical_gaps(X,loop.w_projector,y).masked_fill(torch.arange(W.shape[1])[None,:]==y[:,None],float("inf")).min(dim=1).values
        report.update(end_W_sha256=data_sha256(loop.w_projector),end_margins=end.tolist())
    finally:_SCOPE.reset(t)

def historic_margin_update_if_scoped(loop,read,error,logits,out,gain,*,optimizer,weight_decay):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop:return None
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.cortex.spiking_language import _update_projector
    f=s["fork"];pending=f["pending"]
    if pending is None or pending[0] is not out or not f["admitted"] or not s["core"].life.training_active or optimizer!="sgd" or weight_decay!=0.:
        raise RuntimeError("Actual native local historical-margin event required")
    row=pending[1];slot=(row["pair_index"],row["position"]);col=loop.token_to_col[row["target"]]
    if slot in s["visited"] or not row["native_event"] or not row["error_observed"] or data_sha256(logits)!=row["raw_logits_sha256"]:
        raise RuntimeError("Historical margin native local source mismatch")
    x=read.to(loop.w_projector);e=error.to(loop.w_projector);W=loop.w_projector
    z=x@W;ce=-torch.softmax(z,dim=0);ce[col]+=1.
    if not torch.equal(z,logits) or not torch.equal(ce,e) or not math.isfinite(gain) or gain<0:raise RuntimeError("Exact native CE direction")
    X,y,floor=s["X"],s["y"],s["floor"];a=float(gain);before=W.clone();outer=torch.outer(x,e);checks=0
    if len(X):
        gaps=historical_gaps(X,W,y);other=torch.arange(W.shape[1])[None,:]!=y[:,None]
        if bool(((gaps<floor[:,None])&other).any()):raise RuntimeError("Historical margin floor was broken before write")
        a=exact_interval_cap(X,x,e,gaps,y,floor,a)
    nominal=a
    for attempt in range(13):
        candidate=before.clone();candidate.add_(outer,alpha=a)
        if not len(X):break
        after=historical_gaps(X,candidate,y);checks+=1
        if not bool(((after<floor[:,None])&other).any()):break
        a=a*(.999 if attempt==0 else .5) if attempt<11 else 0.
    else:raise RuntimeError("Exact historical margin floor violated")
    raw,applied=_update_projector(W,x,e,a,optimizer="sgd",weight_decay=0.)
    if not torch.equal(W,candidate):raise RuntimeError("Rounded historical margin native update mismatch")
    s["visited"].add(slot)
    s["report"]["rows"].append(dict(pair_index=slot[0],position=slot[1],tick=row["physical_tick_ids"][-1],target=row["target"],target_col=col,
        actual_read=x.tolist(),actual_error=e.tolist(),native_logits_sha256=row["raw_logits_sha256"],native_gain=float(gain),nominal_gain=nominal,
        actual_gain=a,backtracks=attempt,margin_checks=checks,applied_norm=applied,after_W_sha256=data_sha256(W),
        min_floor_slack=float((after-floor[:,None])[other].min()) if len(X) else None))
    return raw,applied
