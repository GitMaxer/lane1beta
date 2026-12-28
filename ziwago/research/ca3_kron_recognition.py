"""Research-only scalar pair-recognition projection, not vector retrieval."""
from __future__ import annotations
import math
import torch

def feature(key,value):
    if (key.ndim!=1 or value.shape!=key.shape or len(key)<2 or
        any(x.dtype!=torch.float32 or x.device.type!="cpu" or not bool(((x==1)|(x==-1)).all()) for x in (key,value))):
        raise ValueError("native bipolar pair required")
    a=torch.outer(value,key);a.fill_diagonal_(0.)
    return a

@torch.no_grad()
def score(w,key,value):
    a=feature(key,value)
    if (w.shape!=a.shape or w.dtype!=torch.float32 or w.device.type!="cpu" or
        not bool(torch.isfinite(w).all()) or bool(w.diag().count_nonzero()) or not bool((w.abs()<=1).all())):raise ValueError("native matrix required")
    return float((w*a).sum()/len(key))

@torch.no_grad()
def kron_update(w,key,value,*,target=1.,eta=1.):
    if not math.isfinite(target) or not 0<=target<=1 or not math.isfinite(eta) or not 0<=eta<=1:raise ValueError("bounded recognition rule required")
    current=score(w,key,value);a=feature(key,value)
    # Masked Frobenius norm is n(n-1); scalar strength normalized
    # by n so a unit target maps to dot product n.
    out=(w+eta*(target-current)*len(key)*a/a.square().sum()).clamp(-1.,1.)
    out.fill_diagonal_(0.)
    return out
