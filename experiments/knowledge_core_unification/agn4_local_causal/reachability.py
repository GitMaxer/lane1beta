"""Conservative per-cell bound under the actual conserved dendritic sphere.
An optimistic coordinate-wise reachable envelope (not jointly feasible) and
native deterministic margin prediction from already available inputs. Useful
for ruling out event changes, NOT for proving that an arbitrary desired
pattern is realizable. Source and comparator remain unchanged.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from physical_prediction import predict

def coordinate_envelope(g,angle=.60):
    g=np.asarray(g,dtype=np.float64).reshape(-1);n=len(g)
    if n<3 or not 0<=angle<=math.pi/4 or not np.isfinite(g).all() or np.any((g<0)|(g>8)):raise ValueError('bad native sphere')
    mu=float(g.mean());x=g-mu;rho=float(np.linalg.norm(x))
    if rho<1e-12:return g.copy(),g.copy()
    u=x/rho;k=math.sqrt(1.-1./n);q=np.sqrt(np.maximum(0.,k*k-u*u))
    hi_angle=np.minimum(angle,np.arccos(np.clip(u/k,-1.,1.)));lo_angle=np.minimum(angle,np.arccos(np.clip(-u/k,-1.,1.)))
    hi=mu+rho*(u*np.cos(hi_angle)+q*np.sin(hi_angle));lo=mu+rho*(u*np.cos(lo_angle)-q*np.sin(lo_angle))
    # Coordinate bound only; clipping to allowed range tightens an upper bound.
    return np.minimum(lo.clip(0,8),g),np.maximum(hi.clip(0,8),g)

def reachable(pre,g,angle=.60):
    raw=g.detach().cpu().numpy();lo,hi=coordinate_envelope(raw,angle)
    L=torch.as_tensor(lo.reshape(raw.shape),dtype=g.dtype,device=g.device);H=torch.as_tensor(hi.reshape(raw.shape),dtype=g.dtype,device=g.device)
    m,der=predict(pre,g);l,dl=predict(pre,L);h,dh=predict(pre,H)
    # Native basal response should be monotone for this derivative domain;
    # ambiguous sign or nonmonotone endpoints -> bound unavailable, fail closed.
    if bool((torch.minimum(torch.minimum(der,dl),dh)<-1e-7).any()) or bool((l>m+2e-5).any()) or bool((h<m-2e-5).any()):raise RuntimeError('unsupported monotone physiological bound')
    # Widen by 2e-5 for FP32 exact-step tolerance. Only use to rule out, not to
    # claim crossing. Refractory/down eligibility is a prior-state predicate.
    eps=2e-5;opened=pre.open_mask;up=(m<=0)&(h>=-eps)&opened;down=(m>0)&(l<=eps)&opened
    return dict(up=up.detach().cpu().numpy().reshape(-1),down=down.detach().cpu().numpy().reshape(-1),baseline=(m>0).detach().cpu().numpy().reshape(-1),open=opened.detach().cpu().numpy().reshape(-1),lo=lo,hi=hi,min_margin=l.detach().cpu().numpy().reshape(-1),max_margin=h.detach().cpu().numpy().reshape(-1))
