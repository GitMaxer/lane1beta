"""Research-only pair-difference loss on actually observed training rows."""
from __future__ import annotations
import math
import torch

@torch.no_grad()
def fit_contrast(x,targets,vocab,pairs,*,strength=1.,ridge=.001):
    if (x.ndim!=2 or len(x)<1 or x.device.type!="cpu" or not x.is_floating_point()
        or not bool(torch.isfinite(x).all()) or not bool((x.norm(dim=1)>0).all())
        or targets.shape!=(len(x),) or targets.dtype!=torch.long or len(vocab)<2 or len(set(vocab))!=len(vocab)
        or not set(targets.tolist())<=set(vocab) or not math.isfinite(strength) or strength<0 or not math.isfinite(ridge) or ridge<=0):
        raise ValueError("invalid native contrast rows")
    x=x.double();y=torch.full((len(x),len(vocab)),-1./len(vocab),dtype=torch.float64)
    for i,token in enumerate(targets.tolist()):y[i,vocab.index(token)]+=1.
    gram=x.T@x;cross=x.T@y;differences=[]
    if pairs:
        if any(type(p) is not tuple or len(p)!=2 or any(type(i) is not int or not 0<=i<len(x) for i in p) or p[0]==p[1] for p in pairs):raise ValueError("invalid actual pair indices")
        a,b=zip(*pairs);dx=x[list(a)]-x[list(b)];dy=y[list(a)]-y[list(b)]
        gram+=strength*dx.T@dx;cross+=strength*dx.T@dy
        differences=[dict(left=i,right=j,feature_norm=float(dx[k].norm()),target_norm=float(dy[k].norm())) for k,(i,j) in enumerate(pairs)]
    gram.diagonal().add_(ridge)
    w=torch.linalg.solve(gram,cross)
    if not bool(torch.isfinite(w).all()):raise ValueError("invalid contrast solution")
    return w,differences
