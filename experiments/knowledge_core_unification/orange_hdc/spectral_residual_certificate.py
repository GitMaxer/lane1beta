"""Finite FP64 bound for truncating spectral score-residual rows."""
import torch
def evaluate(base,h,C,k):
    if base.dtype!=torch.float64 or h.dtype!=torch.float64 or C.dtype!=torch.float64 or not 1<=k<=len(h) or C.shape!=(len(h),len(base)) or not torch.isfinite(base).all() or not torch.isfinite(h).all() or not torch.isfinite(C).all():raise ValueError('finite shape')
    mx=C.abs().amax(dim=1);s=base+h[:k]@C[:k]
    eps=64*torch.finfo(torch.float64).eps*(float(base.abs().max())+float(h.abs()@mx)+1.)
    err=float(h[k:].abs()@mx[k:])+eps
    vals,ids=s.topk(2);gap=float(vals[0]-vals[1])
    return s,dict(winner=int(ids[0]),gap=gap,error_bound=err,certified=gap>2*err)
