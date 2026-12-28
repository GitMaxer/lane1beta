"""Detached conditional orthogonal read-drift identification; never transports W."""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch

REL_TOL=1e-10
ABS_TOL=1e-12
SIGN_TOL=1e-10


def finite(name,x,ndim):
    if not isinstance(x,torch.Tensor) or x.ndim!=ndim or not x.is_floating_point():
        raise ValueError(f'{name} must be a floating {ndim}D tensor')
    x=x.detach().cpu().double()
    if not bool(torch.isfinite(x).all()):raise ValueError(f'{name} nonfinite')
    return x


@dataclass(frozen=True)
class PairedRead:
    seed:int
    group:str
    key:str
    position:int
    pre:torch.Tensor|None
    post:torch.Tensor|None
    split:str


def select_pairs(rows,split,*,fit_seed):
    """Split by complete group and seed; abstain on either missing event."""
    if split not in ('fit','heldout'):raise ValueError('bad split')
    seen=set();groups={};admitted=[];absent=[]
    for r in rows:
        if r.split not in ('fit','heldout'):raise ValueError('bad row split')
        k=(r.seed,r.group)
        if k in groups and groups[k]!=r.split:raise ValueError('cue group leakage')
        groups[k]=r.split
        if (r.seed,r.key,r.position) in seen:raise ValueError('duplicate pair')
        seen.add((r.seed,r.key,r.position))
        if r.split=='fit' and r.seed!=fit_seed:raise ValueError('heldout seed leakage')
        if r.split!=split:continue
        if r.pre is None or r.post is None:absent.append(r)
        else:admitted.append(r)
    return admitted,absent


@dataclass(frozen=True)
class Alignment:
    means_pre:torch.Tensor
    means_post:torch.Tensor
    U:torch.Tensor
    V:torch.Tensor
    singular:torch.Tensor
    rank:int
    cutoff:float
    train_rows:int
    train_groups:int
    fit_residual_fro:float
    train_centered_pre_norm:float
    train_centered_post_norm:float


def fit(rows,*,fit_seed):
    chosen,missing=select_pairs(rows,'fit',fit_seed=fit_seed)
    if len(chosen)<2:raise ValueError('insufficient paired train events')
    X=torch.stack([finite('pre',r.pre,1) for r in chosen]);Y=torch.stack([finite('post',r.post,1) for r in chosen])
    if X.shape!=Y.shape or not X.shape[1]:raise ValueError('geometry mismatch')
    # Equal weight to each whole cue family, then equal rows within family.
    # The weighted means and SVD never see heldout rows or seed.
    group_count={g:sum(r.group==g for r in chosen) for g in {r.group for r in chosen}}
    p=torch.tensor([1./(len(group_count)*group_count[r.group]) for r in chosen],dtype=torch.float64)
    mx=p@X;my=p@Y
    xc=X-mx;yc=Y-my
    xw=xc*p.sqrt().unsqueeze(1);yw=yc*p.sqrt().unsqueeze(1)
    # Exact retained SVD of cross-covariance Y^T X (post->pre).
    u,s,vh=torch.linalg.svd(yw.T@xw,full_matrices=False)
    cutoff=max(ABS_TOL,REL_TOL*float(s[0]))
    rank=int((s>cutoff).sum())
    Ur=u[:,:rank];Vr=vh[:rank,:].T
    # Report identified fit component only. Arbitrary nullspace completion
    # is intentionally never chosen; residual includes unidentified mass.
    fiterr=float((yw@Ur@Vr.T-xw).norm())
    return Alignment(mx,my,Ur,Vr,s,rank,cutoff,len(chosen),len(group_count),fiterr,float(xw.norm()),float(yw.norm())),missing


def contrast_bounds(model,y,w,bias=0.):
    """Finite closed envelope over orthogonal completions of retained rank.

    w is a pre-state contrast (D,) or matrix (D,C), e.g. W_t-W_r.
    Bias is native fixed pre bias or vector; for the native linear SLL it is 0.
    The affine translation uses only train means. This is a geometric envelope,
    *not* a confidence interval or a certified prediction of the real post state.
    """
    y=finite('post read',y,1);y=y-model.means_post
    vector=w.ndim==1
    w=finite('contrast',w,1 if vector else 2)
    if vector:w=w.unsqueeze(1)
    if y.shape!=model.means_post.shape or w.shape[0]!=model.means_pre.numel():raise ValueError('contrast geometry mismatch')
    b=torch.as_tensor(bias,dtype=torch.float64)
    if b.ndim>1 or (b.ndim==1 and b.numel()!=w.shape[1]) or not bool(torch.isfinite(b).all()):raise ValueError('invalid native bias')
    a=y@model.U
    v=model.V.T@w
    identified=a@v+model.means_pre@w+b
    # Direct residual norm avoids subtracting two nearly equal squared norms.
    yu=y-a@model.U.T
    wp=w-model.V@v
    radius=yu.norm()*wp.norm(dim=0)
    low=identified-radius;high=identified+radius
    if not bool(torch.isfinite(low).all() and torch.isfinite(high).all()):raise ValueError('nonfinite interval')
    sign=torch.where(low>SIGN_TOL,torch.ones_like(low,dtype=torch.int64),torch.where(high< -SIGN_TOL,-torch.ones_like(high,dtype=torch.int64),torch.zeros_like(high,dtype=torch.int64)))
    out=dict(identified=identified,radius=radius,lower=low,upper=high,sign=sign)
    return {k:x[0] for k,x in out.items()} if vector else out


def geometry_drift(pre,post):
    """Raw (not normalized) norm/Gram drift; missing event never zero-imputed."""
    x=finite('pre',pre,2);y=finite('post',post,2)
    if x.shape!=y.shape or not x.numel():raise ValueError('invalid paired geometry')
    gx=x@x.T;gy=y@y.T
    cos=(x*y).sum(1)/(x.norm(dim=1)*y.norm(dim=1)).clamp_min(1e-300)
    return dict(pre_norm=x.norm(dim=1),post_norm=y.norm(dim=1),paired_l2=(y-x).norm(dim=1),paired_cosine=cos,
                pre_gram=gx,post_gram=gy,gram_fro_delta=(gy-gx).norm(),gram_relative_fro=(gy-gx).norm()/gx.norm().clamp_min(1e-300))
