"""Research-only conservative ideal FD ridge decision bound.

Under exact FD algebra, 0 <= G-B^TB <= delta I. Exact diagonal D has
0 <= D <= delta I, thus -delta I <= (G-B^TB)-D <= delta I.
This bounds the discarded covariance effect on an exact dense ridge fit;
finite precision allowance is empirical CPU FP64, no universal release claim.
"""
from __future__ import annotations
import torch
from .diagonal_restored_ridge import DiagonalRestoredRidge

@torch.no_grad()
def certify(m,x,mode="restored"):
    if (type(m) is not DiagonalRestoredRidge or mode not in ("restored","truncated") or
        x.ndim!=2 or x.shape[1]!=m.width or x.dtype!=torch.float64 or x.device.type!="cpu" or
        not bool(torch.isfinite(x).all())):raise ValueError("unbound ridge certificate input")
    w=m.solve(mode);p=x@w;u=x@m.b.T
    if not bool(torch.isfinite(w).all() and torch.isfinite(p).all() and torch.isfinite(u).all()):raise ValueError("nonfinite ridge certificate")
    # Lower matrix L = B^TB + lambda I is PSD below actual Gram + ridge.
    # x^T L^-1 x computed by Woodbury, with conservative norm fallback.
    lam=m.ridge
    L_inv=torch.eye(len(m.b),dtype=torch.float64)+m.b@m.b.T/lam
    mah=x.square().sum(1)/lam-(u*torch.linalg.solve(L_inv,u.T).T).sum(1)/(lam*lam)
    upper_mah=(mah+1e-8*(1+x.square().sum(1)/lam)).clamp(min=0.)
    if not bool(torch.isfinite(upper_mah).all()):raise ValueError("nonfinite ridge quadratic form")
    # Bound exact FD matrix gap ideal; SVD numerical allowance explicitly
    # proportional to trace and number of observations, not a formal BLAS proof.
    delta=m.total_shrink+1e-9*(1+float(m.diagonal.sum()))*max(1,m.n)
    r=m.residual();sqrt_r=r.sqrt();out=[]
    for i,c in enumerate(p.argmax(1).tolist()):
        diff=w[:,c,None]-w;gap=p[i,c]-p[i]
        spectral=delta*diff.norm(dim=0)
        if mode=="restored":
            a=diff.abs()*sqrt_r[:,None];off=sqrt_r[:,None]*(a.sum(0,keepdim=True)-a).clamp(min=0.)
            bound=torch.minimum(spectral,off.norm(dim=0)+1e-8*(1+spectral))
        else:bound=spectral
        # Resolve against exact dense score difference, not accuracy labels.
        naive=x[i].norm()/lam*bound
        tight=upper_mah[i].sqrt()/lam**.5*bound
        error=torch.minimum(naive,tight)+1e-8*(1+gap.abs())
        lower=gap-error;lower[c]=torch.inf;minimum=float(lower.min())
        out.append(dict(winner=c,certified=minimum>0,minimum_margin=minimum,max_error_bound=float(error.max()),execution_permitted=False))
    return out,p
