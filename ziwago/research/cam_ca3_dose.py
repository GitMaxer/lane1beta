"""Experimental, bounded native rank-one redundancy dosing.

The geometry is that of the off-diagonal Hebbian write, not semantic
similarity. No labels or inference output enter dosing. Native n_stored keeps
counting real informative observations even when a write has zero mass.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import math
import torch

_SCOPE=ContextVar("cam_ca3_dose",default=None)
MODES=("adaptive","delta_only","decay_only","yoked")


def offdiag_novelty(code, history, width):
    """1 - max positive normalized Frobenius overlap of Hebbian increments.

    A bipolar code and its negative have identical outer products. Exact
    bit counts eliminate floating ambiguity in the closest increment.
    """
    if (type(width) is not int or not 8<=width<=2048 or type(code) is not int
        or not 0<=code<(1<<width) or type(history) is not tuple or len(history)>128
        or any(type(v) is not int or not 0<=v<(1<<width) for v in history)):
        raise ValueError("Bounded exact bipolar write history required")
    maximum=max((max(0,(width-2*(code^v).bit_count())**2-width) for v in history),default=0)
    return 1-maximum/(width*(width-1))


@contextmanager
def dose_writer_trial(owner,*,mode,start,stop,yoked=(),disposable=False):
    from .cam_ca3_auto_writer import _SCOPE as native
    from .cam_ca3_subspace import _SCOPE as subspace
    from .cam_ca3_information import _SCOPE as information
    outer=native.get()
    if (disposable is not True or mode not in MODES or _SCOPE.get() is not None
        or subspace.get() is not None or information.get() is not None
        or outer is None or outer["owner"] is not owner or outer["policy"].mode!="native"
        or outer["rows"] or outer["pending"] is not None or owner.tick_n!=0
        or owner.n_stored!=0 or not bool((owner.w_ca3==0).all())
        or not 8<=owner.cfg.n_ca3<=2048 or type(start) is not int or type(stop) is not int
        or not 0<=start<stop<=len(outer["schedule"]) or type(yoked) is not tuple
        or (mode=="yoked" and (len(yoked)!=stop-start or any(
            type(x) not in (int,float) or not math.isfinite(x) or not 0<=x<=1 for x in yoked)))
        or (mode!="yoked" and yoked)):
        raise ValueError("Exact fresh native disposable dose scope and bounded schedule required")
    rows=[];s=dict(owner=owner,outer=outer,mode=mode,start=start,stop=stop,
                   yoked=yoked,history=[],rows=rows,pending=None)
    token=_SCOPE.set(s)
    try:
        yield rows
        if s["pending"] is not None or len(rows)!=len(outer["rows"]) or len(rows)!=len(outer["schedule"]):
            raise RuntimeError("Incomplete actual CA3 dose receipts")
    finally:_SCOPE.reset(token)


def preflight(owner):
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner:return
    from .cam_ca3_subspace import _SCOPE as subspace
    from .cam_ca3_information import _SCOPE as information
    if subspace.get() is not None or information.get() is not None or s["pending"] is not None:
        raise RuntimeError("No stacked or pending CA3 dose writers")


def prepare_if_scoped(owner,xi,base):
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner:return base
    from ziwago.organism.trainer_handoff import data_sha256
    outer=s["outer"];t=len(s["rows"])
    if (outer["pending"] is None or outer["pending"]["tick"]!=owner.tick_n
        or owner.n_stored!=t or s["pending"] is not None or len(s["history"])!=t
        or xi.dtype!=torch.float32 or xi.device.type!="cpu" or xi.ndim!=1
        or not bool(((xi==1)|(xi==-1)).all()) or not 0<base<=1):
        raise RuntimeError("Actual native bipolar source and dose chronology required")
    packed=0
    for bit in (xi>0).tolist():packed=(packed<<1)|bit
    novelty=offdiag_novelty(packed,tuple(s["history"]),xi.numel())
    active=s["start"]<=t<s["stop"]
    d=(s["yoked"][t-s["start"]] if s["mode"]=="yoked" else novelty) if active else 1.
    delta_dose=1. if s["mode"]=="decay_only" else d
    decay_dose=1. if s["mode"]=="delta_only" else d
    factor=base**decay_dose
    s["pending"]=dict(tick=owner.tick_n,active=active,source_sha256=data_sha256(xi),
        comparisons=len(s["history"]),novelty=novelty,dose=d,delta_dose=delta_dose,
        decay_dose=decay_dose,base_decay=base,actual_decay=factor,packed=packed)
    return factor


def delta_if_scoped(owner,xi,native_delta):
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner:return None
    from ziwago.organism.trainer_handoff import data_sha256
    p=s["pending"]
    if p is None or p["tick"]!=owner.tick_n or p["source_sha256"]!=data_sha256(xi):
        raise RuntimeError("Dose delta requires actual same-tick source")
    d=p["delta_dose"]
    delta=native_delta if d==1. else native_delta*d
    p["base_delta_sha256"]=data_sha256(native_delta)
    p["actual_delta_sha256"]=data_sha256(delta)
    s["history"].append(p.pop("packed"));s["rows"].append(p);s["pending"]=None
    return delta
