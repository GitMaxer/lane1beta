"""Research-only native teacher pair-difference contrast, full vocab dual fit."""
from __future__ import annotations
import math
import torch

@torch.no_grad()
def fit_pair_dual(x,targets,vocab,pairs,*,strength=1.,ridge=.01,block=1024):
    if (x.ndim!=2 or len(x)<1 or x.device.type!="cpu" or not x.is_floating_point()
        or not bool(torch.isfinite(x).all() and (x.norm(dim=1)>0).all())
        or targets.shape!=(len(x),) or targets.dtype!=torch.long or len(set(vocab))!=len(vocab) or len(vocab)<2
        or not set(targets.tolist())<=set(vocab) or not math.isfinite(strength) or strength<0 or not math.isfinite(ridge) or ridge<=0 or type(block) is not int or block<1):
        raise ValueError("invalid native teacher rows")
    pairs=tuple(pairs)
    if len(set(pairs))!=len(pairs) or any(type(p) is not tuple or len(p)!=2 or any(type(i) is not int or not 0<=i<len(x) for i in p) or p[0]==p[1] or targets[p[0]]==targets[p[1]] for p in pairs):raise ValueError("invalid actual pair contrast")
    a=x.double();labels=torch.tensor([vocab.index(t) for t in targets.tolist()])
    if pairs and strength:
        left,right=zip(*pairs);delta=a[list(left)]-a[list(right)]
        if not bool((delta.norm(dim=1)>1e-12).all()):raise ValueError("native indistinguishable labelled pair")
        a=torch.cat((a,delta*math.sqrt(strength)))
    k=a@a.T;k.diagonal().add_(ridge);factor=torch.linalg.cholesky(k);out=torch.empty(x.shape[1],len(vocab),dtype=x.dtype)
    for i in range(0,len(vocab),block):
        j=min(len(vocab),i+block);y=torch.full((len(x),j-i),-1./len(vocab),dtype=torch.float64)
        keep=(labels>=i)&(labels<j);y[keep,labels[keep]-i]+=1
        if pairs and strength:y=torch.cat((y,(y[list(left)]-y[list(right)])*math.sqrt(strength)))
        out[:,i:j]=(a.T@torch.cholesky_solve(y,factor)).to(x.dtype)
    if not bool(torch.isfinite(out).all()):raise ValueError("invalid native pair solution")
    return out
