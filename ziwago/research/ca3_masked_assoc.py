"""Research proposal for CA3 native zero-diagonal bounded heteroassociation."""
from __future__ import annotations
import torch

def masked_ridge(cues,targets,ridge=.1):
    if cues.ndim!=2 or cues.shape!=targets.shape or cues.shape[0]<1 or cues.shape[1]<2 or not torch.isfinite(cues).all() or not torch.isfinite(targets).all() or not 0<ridge:raise ValueError("invalid native pair observations")
    x=cues.double();y=targets.double();n=x.shape[1];w=x.new_zeros(n,n)
    for i in range(n):
        mask=torch.arange(n,device=x.device)!=i
        a=x[:,mask]
        w[i,mask]=a.T@torch.linalg.solve(a@a.T+ridge*torch.eye(len(x),dtype=x.dtype,device=x.device),y[:,i])
    return w.clamp(-1.,1.).to(cues.dtype)
