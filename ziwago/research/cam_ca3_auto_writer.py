"""Experimental native local CA3 auto-associative writer alternatives.
Actual physical source code; same native capacity decay; default Hebb untouched.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch

_SCOPE=ContextVar("cam_ca3_auto_writer",default=None)

@dataclass(frozen=True)
class AutoPolicy:
    mode:str="storkey"
    margin:float=1.
    def __post_init__(self):
        if (self.mode not in ("native","storkey","margin","logistic") or type(self.margin) not in (int,float)
            or not math.isfinite(self.margin) or not .1<=self.margin<=2.):
            raise ValueError("Bounded native local writer policy")

def auto_owner_sha(owner):
    from ziwago.organism.trainer_handoff import data_sha256
    return data_sha256([owner.w_ca3,owner.w_ca3_seq,owner.w_ca3_assoc,owner.n_stored,owner.tick_n,owner._prev_ca3_act])

@contextmanager
def auto_writer_trial(owner,*,policy,schedule,source_sha256,anchor_sha256,disposable=False):
    from ziwago.memory.hippocampus import Hippocampus
    from ziwago.organism.trainer_handoff import runtime_source_sha256
    from .cam_sensory_anchor import _unstacked
    from .cam_ca3_gap import _SCOPE as gap
    if (type(owner) is not Hippocampus or type(policy) is not AutoPolicy or disposable is not True
        or _SCOPE.get() is not None or not _unstacked() or gap.get() is not None or type(schedule) is not tuple
        or not 1<=len(schedule)<=128 or any(type(x) is not str or len(x)!=64 for x in schedule)
        or owner.w_ca3.device.type!="cpu" or owner.w_ca3.dtype!=torch.float32 or owner.w_ca3.numel()>4_000_000
        or not torch.equal(owner.w_ca3,owner.w_ca3.T) or not bool(torch.all(owner.w_ca3.diag()==0))
        or owner._prev_ca3_act is not None or runtime_source_sha256()!=source_sha256 or auto_owner_sha(owner)!=anchor_sha256):
        raise ValueError("Exact bounded disposable native auto writer required")
    s=dict(owner=owner,policy=policy,schedule=schedule,start=owner.tick_n,rows=[],pending=None)
    token=_SCOPE.set(s)
    try:
        yield s["rows"]
        if s["pending"] is not None or len(s["rows"])!=len(schedule):
            raise RuntimeError("Incomplete native local auto-associative writer trial")
    finally:_SCOPE.reset(token)

def auto_begin_if_scoped(owner,ec_in,learn):
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner:return None
    from ziwago.organism.trainer_handoff import data_sha256
    from .cam_sensory_anchor import _unstacked
    from .cam_ca3_gap import _SCOPE as gap
    if (not _unstacked() or gap.get() is not None or not learn or s["pending"] is not None or owner._prev_ca3_act is not None
        or owner.tick_n!=s["start"]+len(s["rows"]) or len(s["rows"])>=len(s["schedule"])
        or data_sha256(ec_in.detach().flatten())!=s["schedule"][len(s["rows"])]):
        raise ValueError("Actual native input and reset must match local writer plan")
    from .cam_ca3_dose import preflight as dose_preflight
    dose_preflight(owner)
    s["pending"]=dict(tick=owner.tick_n+1,before_count=owner.n_stored,input_sha256=s["schedule"][len(s["rows"])],
         pre_auto_sha256=data_sha256(owner.w_ca3),pre_seq_sha256=data_sha256(owner.w_ca3_seq),pre_assoc_sha256=data_sha256(owner.w_ca3_assoc))
    return s

def local_delta(W,xi,policy):
    if (type(policy) is not AutoPolicy or W.ndim!=2 or W.shape[0]!=W.shape[1] or xi.ndim!=1 or xi.numel()!=W.shape[0]
        or W.dtype!=torch.float32 or xi.dtype!=torch.float32 or W.device.type!="cpu" or xi.device.type!="cpu"
        or not bool(torch.isfinite(W).all() and torch.isfinite(xi).all()) or not bool(((xi==1)|(xi==-1)).all())
        or not torch.equal(W,W.T) or not bool((W.diag()==0).all())):
        raise ValueError("Symmetric finite bipolar local auto writer required")
    n=xi.numel()
    if policy.mode=="native":delta=torch.outer(xi,xi)/n
    else:
        field=W@xi
        if policy.mode=="storkey":
            delta=(torch.outer(xi,xi)-torch.outer(xi,field)-torch.outer(field,xi)+2*W)/n
            # Explicit symmetry avoids one-ulp asymmetry from addition order.
            delta=(delta+delta.T)*.5
        else:
            error=(xi*torch.relu(policy.margin-xi*field) if policy.mode=="margin"
                   else 2.*xi*torch.sigmoid(-2.*xi*field))
            delta=(torch.outer(error,xi)+torch.outer(xi,error))/(2*n)
    delta.fill_diagonal_(0.)
    return delta

def auto_delta_if_scoped(owner,xi,native_delta):
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner:return native_delta
    from ziwago.organism.trainer_handoff import data_sha256
    p=s["pending"]
    if p is None or p["tick"]!=owner.tick_n or p["before_count"]!=owner.n_stored or "code_sha256" in p:
        raise RuntimeError("Actual native CA3 writer receipt absent")
    delta=local_delta(owner.w_ca3,xi,s["policy"])
    if s["policy"].mode=="native" and not torch.equal(delta,native_delta):
        raise RuntimeError("Native local Hebb mismatch")
    from .cam_ca3_subspace import subspace_delta_if_scoped
    subspace_delta = subspace_delta_if_scoped(owner, xi, delta)
    if subspace_delta is not None:
        delta = subspace_delta
    from .cam_ca3_information import information_delta_if_scoped
    information_delta = information_delta_if_scoped(owner, xi, delta)
    if information_delta is not None:
        delta = information_delta
    from .cam_ca3_dose import delta_if_scoped as dose_delta_if_scoped
    dose_delta=dose_delta_if_scoped(owner,xi,delta)
    if dose_delta is not None:delta=dose_delta
    p.update(code_sha256=data_sha256(xi),writer_code=xi.int().tolist(),decayed_auto_sha256=data_sha256(owner.w_ca3),
             delta_sha256=data_sha256(delta),delta_norm=float(delta.norm()))
    return native_delta if s["policy"].mode=="native" and subspace_delta is None and dose_delta is None else delta

def auto_finish_if_scoped(owner,s):
    if s is None:return
    from ziwago.organism.trainer_handoff import data_sha256
    p=s["pending"]
    if (p["tick"]!=owner.tick_n or owner.n_stored!=p["before_count"]+1 or "code_sha256" not in p
        or data_sha256(owner.w_ca3_seq)!=p["pre_seq_sha256"] or data_sha256(owner.w_ca3_assoc)!=p["pre_assoc_sha256"]
        or not torch.equal(owner.w_ca3,owner.w_ca3.T) or not bool((owner.w_ca3.diag()==0).all())):
        raise RuntimeError("Actual local auto writer altered an unapproved matrix or event")
    from .cam_ca3_dose import finish_if_scoped as dose_finish
    dose_finish(owner)
    p["after_auto_sha256"]=data_sha256(owner.w_ca3)
    s["rows"].append(p);s["pending"]=None
