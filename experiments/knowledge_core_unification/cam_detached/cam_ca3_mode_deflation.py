"""Detached read-time rank-one common-mode operator comparison.

No persistent mutation or production hook. The learned native matrix stays
fixed; a disposable clone materializes a projected read operator.
"""
from __future__ import annotations
import math
import torch

MODES=("native","uniform","writer_mean","principal","random","gain_matched")


def unit(x):
    norm=float(x.norm())
    if not math.isfinite(norm) or norm<=1e-10:raise ValueError("Degenerate direction")
    return x/norm


def projected_operator(W,writer_codes,*,mode,seed=0):
    if (type(W) is not torch.Tensor or W.dtype!=torch.float32 or W.device.type!="cpu" or W.ndim!=2
        or W.shape[0]!=W.shape[1] or not 8<=W.shape[0]<=2048 or not bool(torch.isfinite(W).all())
        or not torch.equal(W,W.T) or not bool((W.diag()==0).all())
        or type(writer_codes) is not torch.Tensor or writer_codes.dtype!=torch.float32 or writer_codes.device.type!="cpu"
        or writer_codes.ndim!=2 or not 1<=writer_codes.shape[0]<=128 or writer_codes.shape[1]!=W.shape[0]
        or not bool(((writer_codes==1)|(writer_codes==-1)).all()) or mode not in MODES or type(seed) is not int):
        raise ValueError("Bounded native symmetric matrix and observed writer bank required")
    V=W.double();n=len(V)
    values,vectors=torch.linalg.eigh(V)
    principal=vectors[:,-1];uniform=torch.full((n,),1/math.sqrt(n),dtype=torch.float64)
    mean=writer_codes.double().mean(0)
    mean_norm=float(mean.norm())
    mean_direction=unit(mean) if mean_norm>1e-10 else uniform
    if mode=="native":
        q=uniform;candidate=W.clone();factor=1.
    elif mode=="uniform":q=uniform
    elif mode=="writer_mean":q=mean_direction
    elif mode in ("principal","gain_matched"):q=principal
    else:q=unit(torch.randn(n,generator=torch.Generator().manual_seed(seed),dtype=torch.float64))
    if mode!="native":
        # P W P expanded as a rank correction; then retain the
        # native structural invariant of zero self-connections.
        v=V@q
        Y=V-q[:,None]*v[None,:]-v[:,None]*q[None,:]+(q@v)*(q[:,None]*q[None,:])
        Y=(Y+Y.T)*.5;Y.fill_diagonal_(0.)
        factor=float(Y.norm()/V.norm()) if float(V.norm())>0 else 1.
        if mode=="gain_matched":Y=V*factor
        candidate=Y.float()
    if not torch.equal(candidate,candidate.T) or not bool((candidate.diag()==0).all()):
        raise RuntimeError("Projected native structural invariant violated")
    return candidate,dict(mode=mode,direction=q.tolist(),gain_match=factor,
        learned_norm=float(V.norm()),effective_norm=float(candidate.double().norm()),
        delta_norm=float((candidate.double()-V).norm()),principal_eigenvalue=float(values[-1]),
        eigenvalue_after=float(torch.linalg.eigvalsh(candidate.double())[-1]),
        mean_alignment=abs(float(q@mean_direction)),uniform_alignment=abs(float(q@uniform)),
        q_rayleigh_before=float(q@V@q),q_rayleigh_after=float(q@candidate.double()@q))
