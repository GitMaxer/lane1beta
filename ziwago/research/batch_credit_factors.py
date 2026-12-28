"""Detached native external-clock batched/gated eligibility factor witness.

No native owner changes. Preserve each aligned sample before product;
never replace mean of outer products with outer product of means.
"""
from __future__ import annotations
import math
import torch


def batch_factors(pre,error,post,z_pre,theta_m,*,ach,sleep_phase=False,transmission_gate=None):
    if (not all(isinstance(t,torch.Tensor) and t.dtype==torch.float32 and t.device.type=="cpu"
                and torch.isfinite(t).all() for t in (pre,error,post,z_pre))
            or pre.ndim!=2 or not 1<=len(pre)<=8 or error.ndim!=2
            or len(error)!=len(pre) or error.shape!=post.shape or z_pre.shape!=(pre.shape[1],)
            or not 1<=pre.shape[1]<=256 or not 1<=error.shape[1]<=256
            or type(ach) not in (int,float) or not math.isfinite(ach) or not 0<=ach<=1
            or type(theta_m) not in (int,float) or not math.isfinite(theta_m)
            or type(sleep_phase) is not bool):
        raise ValueError("finite bounded native FP32 batch required")
    x=.6*pre+.4*z_pre[None]
    e=error
    if transmission_gate is not None:
        if type(transmission_gate) is not tuple or len(transmission_gate)!=2:
            raise ValueError("aligned pre/post gate tuple required")
        p,q=transmission_gate
        for array,width in ((p,pre.shape[1]),(q,error.shape[1])):
            if (not isinstance(array,torch.Tensor) or array.dtype!=torch.float32
                    or array.device.type!="cpu" or array.ndim!=2
                    or array.shape[0] not in (1,len(pre)) or array.shape[1]!=width
                    or not torch.isfinite(array).all() or not ((array>=0)&(array<=1)).all()):
                raise ValueError("invalid bounded gate geometry")
        x=x*p;e=e*q
    left=e*torch.where(post>theta_m,1.,.5)
    alpha=(.15 if sleep_phase else 1.)*(.5+.5*ach)
    return left,x.detach().clone(),alpha


def batch_hom(left,right,mask):
    if (not isinstance(left,torch.Tensor) or not isinstance(right,torch.Tensor)
            or left.ndim!=2 or right.ndim!=2 or not 1<=len(left)==len(right)<=8
            or left.dtype!=torch.float32 or right.dtype!=torch.float32
            or left.device.type!="cpu" or right.device.type!="cpu"
            or not torch.isfinite(left).all() or not torch.isfinite(right).all()
            or not isinstance(mask,torch.Tensor) or mask.dtype!=torch.bool
            or mask.device.type!="cpu" or mask.shape!=(left.shape[1],right.shape[1])):
        raise ValueError("invalid aligned factor matrices")
    hom=(left.T@right).div_(float(len(left)))*mask
    if not torch.isfinite(hom).all():raise ValueError("nonfinite factor product")
    return hom


def rank_approx(left,right,rank):
    """SVD of unmasked actual factor product; mask only upon decode.

    Returns compact FP32 factors of already batch-normalized product.
    This uses dense *transient* SVD, not a cheap online/native learner.
    """
    if (not isinstance(left,torch.Tensor) or not isinstance(right,torch.Tensor)
            or left.ndim!=2 or right.ndim!=2 or not 1<=len(left)==len(right)<=8
            or left.dtype!=torch.float32 or right.dtype!=torch.float32
            or left.device.type!="cpu" or right.device.type!="cpu"
            or not torch.isfinite(left).all() or not torch.isfinite(right).all()
            or type(rank) is not int or not 1<=rank<=min(left.shape[1],right.shape[1])):
        raise ValueError("invalid projection rank")
    product=(left.double().T@right.double())/len(left)
    u,s,vh=torch.linalg.svd(product,full_matrices=False)
    scale=s[:rank].sqrt()
    l=(u[:,:rank]*scale).T.float()
    r=(vh[:rank]*scale[:,None]).float()
    if not torch.isfinite(l).all() or not torch.isfinite(r).all():raise ValueError("invalid rank approximation")
    return l,r,s
