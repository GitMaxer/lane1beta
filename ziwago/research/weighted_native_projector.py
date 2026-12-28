"""Research-only weighted native teacher ridge; all original tokens compete.

Dual solve on actual observed decoder input. EOS weighting is a training
sample weight, never a post-decoder score offset or vocabulary restriction.
"""
from __future__ import annotations
import math
import torch

@torch.no_grad()
def fit_weighted(x,targets,vocab,*,ridge=.01,weights=None,anchor=None,block=1024):
    if (x.ndim!=2 or len(x)<1 or x.device.type!="cpu" or not x.is_floating_point()
        or not bool(torch.isfinite(x).all() and (x.norm(dim=1)>0).all())
        or targets.shape!=(len(x),) or targets.dtype!=torch.long or len(set(vocab))!=len(vocab) or len(vocab)<2
        or not set(targets.tolist())<=set(vocab) or not math.isfinite(ridge) or ridge<=0 or type(block) is not int or block<1):
        raise ValueError("invalid native teacher rows")
    if weights is None:weights=torch.ones(len(x),dtype=torch.float64)
    if weights.shape!=(len(x),) or not bool(torch.isfinite(weights).all() and (weights>0).all()):raise ValueError("invalid teacher weights")
    if anchor is not None and (anchor.shape!=(x.shape[1],len(vocab)) or anchor.dtype!=x.dtype or not bool(torch.isfinite(anchor).all())):raise ValueError("invalid native projector anchor")
    scale=weights.double().sqrt();a=x.double()*scale[:,None];k=a@a.T;k.diagonal().add_(ridge);factor=torch.linalg.cholesky(k)
    output=torch.empty((x.shape[1],len(vocab)),dtype=x.dtype)
    labels=torch.tensor([vocab.index(t) for t in targets.tolist()])
    # Center every training label over the full existing vocabulary.
    for i in range(0,len(vocab),block):
        j=min(len(vocab),i+block);y=(-scale[:,None]/len(vocab)).expand(-1,j-i).clone()
        keep=(labels>=i)&(labels<j);y[keep,labels[keep]-i]+=scale[keep]
        if anchor is not None:y-=a@anchor[:,i:j].double()
        delta=a.T@torch.cholesky_solve(y,factor)
        if anchor is not None:delta+=anchor[:,i:j].double()
        output[:,i:j]=delta.to(x.dtype)
    if not bool(torch.isfinite(output).all()):raise ValueError("nonfinite native weighted fit")
    return output
