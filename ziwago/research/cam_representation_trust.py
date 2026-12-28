"""Experimental native temporal and Mesh vector local representation trust cap."""
from contextlib import contextmanager
from contextvars import ContextVar
import math,torch
_SCOPE=ContextVar("cam_representation_trust",default=None)

def bounded_step(W,update,gain,mode,tau=.00015):
    if (W.dtype!=torch.float32 or update.dtype!=torch.float32 or W.shape!=update.shape or W.device.type!="cpu" or update.device.type!="cpu"
        or W.ndim!=2 or W.numel()>1_000_000 or not bool(torch.isfinite(W).all() and torch.isfinite(update).all()) or bool((W.abs()>2).any())
        or not math.isfinite(gain) or gain<0 or mode not in ("native","half","trust") or not 1e-6<=tau<=.01):
        raise ValueError("Exact bounded local native representation proposal")
    norm=float(update.double().norm());cap=tau*float(W.double().norm())
    a=1. if mode=="native" else .5 if mode=="half" else min(1.,cap/(gain*norm)) if gain*norm>0 else 1.
    nominal=a
    for attempt in range(13):
        candidate=W.clone().add_(update,alpha=gain*a).clamp_(-2.,2.)
        n=float((candidate.double()-W.double()).norm())
        if mode!="trust" or n<=cap:break
        a=a*(.999 if attempt==0 else .5) if attempt<11 else 0.
    else:raise RuntimeError("Rounded native encoder trust cap failed")
    return candidate,dict(mode=mode,cap=cap,request_norm=gain*norm,nominal_scale=nominal,actual_scale=a,backtracks=attempt,applied_norm=n)

@contextmanager
def representation_trust_trial(core,*,mode,anchor_sha256,source_sha256,training_sha256,disposable=False):
    from .cam_stepwise import _identity
    from .cam_fork_credit import _SCOPE as fork
    from .cam_temporal_eligibility import _SCOPE as temporal
    from .cam_mesh_weighted_certificate import _audit_tensor
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop;f=fork.get()
    if (mode not in ("native","half","trust") or disposable is not True or _SCOPE.get() is not None or temporal.get() is not None
        or f is None or f["core"] is not core or f["manifest"]!=training_sha256
        or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256 or core.life.training_active or core._evaluation_depth
        or not getattr(loop,"representation_updates_enabled",True) or loop.temporal_encoder.device.type!="cpu" or loop.mesh_vector_encoder.device.type!="cpu"):
        raise ValueError("Exact scoped native representation gain")
    require_quiescent_prediction_credit(loop,"native representation trust")
    rows=[];report=dict(mode=mode,tau=.00015,rows=rows,start_W={k:_audit_tensor(getattr(loop,k)) for k in ("temporal_encoder","mesh_vector_encoder")})
    s=dict(core=core,loop=loop,fork=f,mode=mode,rows=rows,visited=set());tok=_SCOPE.set(s)
    try:
        yield report
        expected={(r["pair_index"],r["position"],k) for r in f["rows"] if r["updated"] for k in ("temporal_encoder","mesh_vector_encoder")}
        if expected!=s["visited"] or f["pending"] is not None or runtime_source_sha256()!=source_sha256:raise RuntimeError("Incomplete native representation trust receipt")
        report["end_sha256"]={k:data_sha256(getattr(loop,k)) for k in ("temporal_encoder","mesh_vector_encoder")}
    finally:_SCOPE.reset(tok)

def representation_update_if_scoped(loop,kind,W,update,gain,out,logits,left,right,binding=None):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop:return None
    from .cam_temporal_eligibility import _SCOPE as temporal
    from .cam_mesh_weighted_certificate import _audit_tensor
    from ziwago.organism.trainer_handoff import data_sha256
    f=s["fork"];pending=f["pending"]
    if (kind not in ("temporal_encoder","mesh_vector_encoder") or W is not getattr(loop,kind) or temporal.get() is not None
        or pending is None or pending[0] is not out or not f["admitted"] or not s["core"].life.training_active):
        raise RuntimeError("Actual native local representation event required")
    r=pending[1];slot=(r["pair_index"],r["position"],kind)
    if slot in s["visited"] or not r["native_event"] or not r["error_observed"] or data_sha256(logits)!=r["raw_logits_sha256"]:
        raise RuntimeError("Native actual representation source identity")
    expected=left.T@right
    if binding is not None:expected.add_(binding)
    expected=expected/float(loop.temporal_bins)
    if not torch.equal(expected,update):raise RuntimeError("Native local representation proposal differs")
    candidate,receipt=bounded_step(W,update,gain,s["mode"])
    s["visited"].add(slot)
    s["rows"].append(dict(**receipt,kind=kind,pair_index=slot[0],position=slot[1],tick=r["physical_tick_ids"][-1],native_logits_sha256=r["raw_logits_sha256"],
        native_gain=float(gain),denominator=loop.temporal_bins,before_sha256=data_sha256(W),after_sha256=data_sha256(candidate),
        update_sha256=data_sha256(update),left=_audit_tensor(left),right=_audit_tensor(right),binding=_audit_tensor(binding) if binding is not None else None))
    return candidate
