"""TRAIN-only constrained EC phase projection attenuation.

Detached research operation; no production hook, no held inputs in fit.
Protect normalized physical prefix and attenuate within-family residual
directions in its orthogonal complement.
"""
from __future__ import annotations
import math
import torch

MODES=("native","learned","random","isotropic","full")


def normalized(x):
    if (type(x) is not torch.Tensor or x.dtype!=torch.float32 or x.device.type!="cpu" or x.ndim!=2
        or not 1<=x.shape[0]<=128 or not 8<=x.shape[1]<=256 or not bool(torch.isfinite(x).all())):
        raise ValueError("Bounded finite native EC inputs required")
    rms=x.square().mean(-1,keepdim=True).sqrt()
    if not bool(torch.isfinite(rms).all() and (rms>=1e-6).all()):
        raise ValueError("Degenerate or overflowed physical input")
    return (x/rms).double()


def fit_shrink(W,prefix,variants,owner_indices,*,mode,seed=0,strength=.75):
    if (type(W) is not torch.Tensor or W.dtype!=torch.float32 or W.device.type!="cpu"
        or W.ndim!=2 or W.shape[0]!=W.shape[1] or not bool(torch.isfinite(W).all())
        or mode not in MODES or type(seed) is not int or type(strength) not in (int,float)
        or not math.isfinite(strength) or not 0<=strength<=1
        or type(owner_indices) is not tuple or len(owner_indices)!=len(variants)
        or any(type(i) is not int or not 0<=i<len(prefix) for i in owner_indices)):
        raise ValueError("Bounded physical training-only phase fit required")
    X=normalized(prefix);Z=normalized(variants)
    width=W.shape[0]
    if X.shape[1]!=width or Z.shape[1]!=width:raise ValueError("EC width mismatch")
    _,s,Vh=torch.linalg.svd(X,full_matrices=True)
    rank=int((s>max(1e-10,float(s[0])*1e-9)).sum())
    B=Vh[rank:].T.contiguous()
    residual=(Z-X[list(owner_indices)])@B
    dim=B.shape[1]
    if dim:
        _,rsv,R=torch.linalg.svd(residual,full_matrices=False)
        usable=int((rsv>max(1e-10,float(rsv[0])*1e-9)).sum())
        k=min(max(1,dim//2),16,usable)
    else:
        rsv=torch.empty(0,dtype=torch.float64);k=0
    lam=float(strength)
    if mode=="native" or k==0:
        U=B[:,:0];lam=0.
    elif mode=="learned":
        U=(B@R[:k].T).contiguous()
    elif mode=="random":
        generator=torch.Generator().manual_seed(seed)
        V=torch.linalg.qr(torch.randn(dim,k,generator=generator,dtype=torch.float64),mode="reduced").Q
        U=(B@V).contiguous()
    else:
        U=B
        if mode=="isotropic":lam*=math.sqrt(k/dim)
    # Right-multiplication changes only directions in protected nullspace.
    delta=-lam*((W.double()@U)@U.T)
    new=(W.double()+delta).float()
    shift=float(((new.double()-W.double())@X.T).abs().max())
    if shift>2e-5:raise RuntimeError("Protected physical prefix projection drift")
    return new,dict(mode=mode,anchor_rank=rank,null_dim=dim,selected_rank=k,applied_rank=U.shape[1],
                    strength=lam,basis=U.tolist(),max_projection_drift=shift,
                    delta_norm=float((new.double()-W.double()).norm()),
                    residual_energy=float(residual.square().sum()),residual_singular_values=rsv.tolist())
