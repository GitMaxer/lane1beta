"""Research-only train-source DG excitability/usage threshold proposal."""
from __future__ import annotations
import torch

def update(threshold,usage,ticks,k,eta=.8,bound=.6):
    if (threshold.ndim!=1 or usage.shape!=threshold.shape or type(ticks) is not int or ticks<1 or type(k) is not int or not 1<=k<=len(usage) or not 0<eta<=2 or bound<=0 or not torch.isfinite(threshold).all() or not torch.isfinite(usage).all() or bool((usage<0).any()) or abs(float(usage.sum())-ticks*k)>1e-4):
        raise ValueError("invalid native DG usage receipt")
    out=threshold+eta*(usage/ticks-k/len(usage))
    out=out-out.mean()
    return out.clamp(-bound,bound)
