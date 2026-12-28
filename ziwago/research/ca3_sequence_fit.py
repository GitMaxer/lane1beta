"""Research-only sufficient-statistic masked native sequence matrix fit."""
from __future__ import annotations
import math
import torch

def masked_sequence_fit(x,y,lam=.1):
    if x.ndim!=2 or x.shape!=y.shape or len(x)<2 or x.shape[1]<2 or not torch.isfinite(x).all() or not torch.isfinite(y).all() or not math.isfinite(lam) or not 0<lam:raise ValueError("invalid native sequence observations")
    a=x.double();b=y.double();d=a.shape[1];g=a.T@a;c=a.T@b;w=torch.zeros(d,d,dtype=torch.float64)
    for i in range(d):
        mask=torch.arange(d)!=i;z=g[mask][:,mask]+lam*torch.eye(d-1,dtype=torch.float64)
        w[i,mask]=torch.linalg.solve(z,c[mask,i])
    return w.clamp(-1,1).to(x.dtype)
