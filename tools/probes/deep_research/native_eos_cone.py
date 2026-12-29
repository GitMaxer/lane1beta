"""Bound an actual local EOS update by train-only signed read directions.

Halfspace normals point in the allowed direction: STOP +x, CONTINUE -x.
No content score is altered by this projection and no inference rule changes.
"""
from __future__ import annotations
import torch

@torch.no_grad()
def cone_project(delta, normals, *, sweeps=96, tol=1e-8):
    if (delta.ndim!=1 or normals.ndim!=2 or normals.shape[1]!=len(delta) or not len(normals)
        or not delta.is_floating_point() or not normals.is_floating_point()
        or not bool(torch.isfinite(delta).all() and torch.isfinite(normals).all())
        or not bool((normals.norm(dim=1)>0).all()) or type(sweeps) is not int or not 1<=sweeps<=512):
        raise ValueError('invalid signed EOS constraints')
    d=delta.double();n=normals.to(d);n=n/n.norm(dim=1,keepdim=True)
    x=d.clone();corrections=torch.zeros_like(n)
    for i in range(sweeps):
        prior=x.clone()
        for j,row in enumerate(n):
            v=x+corrections[j];x=v+row*torch.clamp(-(row@v),min=0.);corrections[j]=v-x
        if float((x-prior).norm())<tol and float((n@x).min())>=-tol:break
    limit=float(d.norm());v=float(x.norm())
    if v>limit and v>0:x*=limit/v
    held=float((n@x).min()) < -tol
    if held:x.zero_()
    return x.to(delta),dict(sweeps=i+1,held_infeasible_numerical=held,proposal_norm=limit,projected_norm=float(x.norm()),min_signed_delta=float((n@x).min()))
