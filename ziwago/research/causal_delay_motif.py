"""Research-only causal lag features for next-state prediction."""
from __future__ import annotations
import torch

def lag_features(seq,t,lags=(0,1,3,7),mode="delay",permutation=None):
    if seq.ndim!=2 or len(lags)<2 or min(lags)!=0 or min(lags)<0 or len(set(lags))!=len(lags) or t<max(lags) or t>=len(seq) or not torch.isfinite(seq[t-max(lags):t+1]).all():raise ValueError("invalid causal history")
    a=torch.stack([seq[t-l] for l in lags])
    if mode=="delay":pass
    elif mode=="current":a=a[0].expand_as(a)
    elif mode=="bag":a=a.mean(0).expand_as(a)
    elif mode=="shuffle":
        if permutation is None or sorted(permutation)!=list(range(len(lags))):raise ValueError("invalid lag permutation")
        a=a[list(permutation)]
    else:raise ValueError("unknown causal feature")
    return a.reshape(-1)

def ridge_fit(x,y,lam=.1):
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or len(x)<2 or not torch.isfinite(x).all() or not torch.isfinite(y).all() or not 0<lam:raise ValueError("invalid training")
    a=x.double();b=y.double();return torch.linalg.solve(a.T@a+lam*torch.eye(a.shape[1],dtype=torch.float64),a.T@b).float()
