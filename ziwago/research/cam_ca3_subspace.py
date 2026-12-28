"""Experimental native CA3 rank-bounded orthogonal residual writer.

Actual native bipolar code only. Modified Gram-Schmidt is a global-in-CA3
mathematical operation, not a local synaptic rule or biological equivalence.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import torch

_SCOPE=ContextVar("cam_ca3_subspace",default=None)

def append_basis(Q,xi,limit):
    if (type(Q) is not torch.Tensor or Q.dtype!=torch.float64 or Q.ndim!=2 or type(xi) is not torch.Tensor or xi.ndim!=1
        or xi.dtype!=torch.float32 or Q.shape[0]!=xi.numel() or type(limit) is not int or not 1<=limit<xi.numel()
        or Q.shape[1]>limit or not bool(torch.isfinite(Q).all() and torch.isfinite(xi).all())
        or not bool(((xi==1)|(xi==-1)).all())):raise ValueError("Bounded native bipolar subspace")
    v=xi.double()
    if Q.shape[1]:
        for _ in range(2):v=v-Q@(Q.T@v)
    norm=float(v.norm());accepted=norm>1e-8*float(xi.double().norm()) and Q.shape[1]<limit
    if not accepted:return Q,None,norm
    q=v/norm;out=torch.cat((Q,q[:,None]),dim=1)
    if float((out.T@out-torch.eye(out.shape[1],dtype=torch.float64)).abs().max())>1e-9:raise RuntimeError("Subspace orthogonality drift")
    return out,q,norm

@contextmanager
def subspace_writer_trial(owner,*,mode,rank_limit,disposable=False):
    from .cam_ca3_auto_writer import _SCOPE as native
    s=native.get()
    if (mode not in ("decayed","projection") or disposable is not True or _SCOPE.get() is not None
        or s is None or s["owner"] is not owner or s["policy"].mode!="native" or s["rows"] or s["pending"] is not None
        or type(rank_limit) is not int or not 1<=rank_limit<owner.w_ca3.shape[0] or rank_limit>128
        or not bool((owner.w_ca3==0).all()) or owner.n_stored!=0):
        raise ValueError("Explicit fresh actual native CA3 subspace writer scope")
    rows=[];state=dict(owner=owner,mode=mode,rank_limit=rank_limit,Q=torch.empty(owner.w_ca3.shape[0],0,dtype=torch.float64),rows=rows)
    token=_SCOPE.set(state)
    try:
        yield rows
        if len(rows)!=len(s["rows"]):raise RuntimeError("Incomplete actual subspace receipts")
    finally:_SCOPE.reset(token)

def subspace_delta_if_scoped(owner,xi,native_delta):
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner:return None
    from .cam_ca3_auto_writer import _SCOPE as native
    from ziwago.organism.trainer_handoff import data_sha256
    outer=native.get()
    if outer is None or outer["owner"] is not owner or outer["pending"] is None or outer["pending"]["tick"]!=owner.tick_n:
        raise RuntimeError("Actual native CA3 writer source required")
    old=s["Q"];Q,q,norm=append_basis(old,xi,s["rank_limit"]);s["Q"]=Q
    if s["mode"]=="decayed":
        delta=torch.zeros_like(owner.w_ca3) if q is None else torch.outer(q,q).to(owner.w_ca3)
        delta.fill_diagonal_(0.)
    else:
        target=(Q@Q.T).to(owner.w_ca3);target.fill_diagonal_(0.)
        # Explicit comparison arm intentionally replaces native decay by
        # whole observed subspace projection and is not biological/local.
        delta=target-owner.w_ca3
    if not torch.equal(delta,delta.T) or not bool((delta.diag()==0).all()):raise RuntimeError("Native projection symmetry broken")
    s["rows"].append(dict(tick=owner.tick_n,rank_before=old.shape[1],rank_after=Q.shape[1],accepted=q is not None,
        residual_norm=norm,basis_sha256=data_sha256(Q),basis_bytes=Q.numel()*8,source_sha256=data_sha256(xi),
        delta_sha256=data_sha256(delta),mode=s["mode"]))
    return delta
