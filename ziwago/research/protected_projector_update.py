"""Research-only exact observed-feature nullspace update for native output W."""
from __future__ import annotations
import math
import torch

def propose(old_w,protected_x,new_x,new_targets,vocab,ridge=.001):
    if old_w.ndim!=2 or protected_x.ndim!=2 or new_x.ndim!=2 or protected_x.shape[1]!=old_w.shape[0] or new_x.shape[1]!=old_w.shape[0] or new_targets.shape!=(len(new_x),) or len(vocab)!=old_w.shape[1] or len(set(vocab))!=len(vocab) or not len(protected_x) or not len(new_x) or not math.isfinite(ridge) or ridge<=0 or any(not torch.isfinite(t).all() for t in (old_w,protected_x,new_x)):raise ValueError("invalid native protected proposal")
    x=protected_x.double();z=new_x.double();w=old_w.double();_,s,vt=torch.linalg.svd(x,full_matrices=False)
    b=vt[s>max(float(s.max())*1e-10,1e-12)]
    n=z-z@b.T@b;n-=n@b.T@b
    col={t:i for i,t in enumerate(vocab)};idx=torch.tensor([col[int(t)] for t in new_targets],dtype=torch.long)
    y=torch.full((len(z),len(vocab)),-1./len(vocab),dtype=torch.float64);y[torch.arange(len(z)),idx]+=1.
    delta=n.T@torch.linalg.solve(n@n.T+ridge*torch.eye(len(n),dtype=torch.float64),y-z@w)
    delta-=b.T@(b@delta)
    exact=float((x@delta).abs().max())
    if exact>1e-7:raise RuntimeError("protected training drive numerical bound failed")
    out=(w+delta).to(old_w.dtype);a=protected_x@old_w;other=protected_x@out
    return out,dict(protected_rank=len(b),new_residual_rank=int(torch.linalg.matrix_rank(n)),max_protected_fp64_delta=exact,max_protected_fp32_delta=float((a-other).abs().max()),protected_argmax_equal=int((a.argmax(1)==other.argmax(1)).sum()),protected_rows=len(x),delta_norm=float(delta.norm()),new_before_correct=int(((new_x@old_w).argmax(1)==idx).sum()),new_after_correct=int(((new_x@out).argmax(1)==idx).sum()),new_rows=len(z),release_permitted=False)
