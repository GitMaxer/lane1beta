"""Research-only exact packed/dense resource backend at topology boundaries."""
from __future__ import annotations
import math
import torch
from .resource_column_archive import digest
from .packed_resource_state import PackedResourceState
from .packed_resource_topology import rebind_after_resets

def fast_pack(u,mask):
    if u.shape!=mask.shape or u.dtype!=torch.float32 or mask.dtype!=torch.bool or not torch.isfinite(u).all():raise ValueError("invalid native resource")
    r,c=u.shape;cols=torch.arange(c);a=u[mask.to(torch.int64).argmax(0),cols].clone();b=u[(~mask).to(torch.int64).argmax(0),cols].clone()
    base=torch.where(mask,a[None,:],b[None,:]);ix=(base.view(torch.int32)!=u.view(torch.int32)).flatten().nonzero().flatten()
    p=PackedResourceState.__new__(PackedResourceState);p.active=a;p.inactive=b;p.indices=ix;p.values=u.flatten()[ix].clone();p.shape=tuple(u.shape);p.mask_sha=digest(mask)
    return p

class HybridResourceState:
    def __init__(self,u,mask,threshold=.005):
        if not 0<=threshold<=1:raise ValueError("invalid backend threshold")
        self.threshold=threshold;self.mask_sha=digest(mask);self.shape=tuple(u.shape);p=fast_pack(u,mask)
        self.packed=p if len(p.indices)/u.numel()<=threshold else None;self.dense=None if self.packed is not None else u.clone()
    @property
    def mode(self):return "packed" if self.packed is not None else "dense"
    def storage(self):return self.packed.storage() if self.packed is not None else self.dense.numel()*4
    def materialize(self,mask):
        if mask.shape!=self.shape or digest(mask)!=self.mask_sha:raise ValueError("stale native topology")
        return self.packed.materialize(mask) if self.packed is not None else self.dense.clone()
    def step(self,pre,dt,gln,mask):
        if self.packed is not None:return self.packed.step(pre,dt,gln,mask,verify_mask=False)
        if pre.shape!=self.shape[1:] or not torch.isfinite(pre).all() or not math.isfinite(dt) or dt<0 or not math.isfinite(gln):raise ValueError("invalid dense resource tick")
        if not dt:return 0
        ratio=dt*max(0.,gln)/500.;u=self.dense
        if 0.<ratio<1e-8:u.add_((1.-u)*(-math.expm1(-ratio))).clamp_(.05,1.)
        else:
            rec=1.-math.exp(-ratio);u.mul_(1.-rec).add_(rec).clamp_(.05,1.)
        if bool(pre.max()>0):u.sub_((pre[None,:]*mask).clamp_(0,1),alpha=.15).clamp_(min=.05)
        return u.numel()
    def rebind(self,old,new,indices):
        if digest(old)!=self.mask_sha or old.shape!=self.shape or new.shape!=self.shape or new.dtype!=torch.bool or not len(indices) or int(indices.min())<0 or int(indices.max())>=old.numel():raise ValueError("invalid native topology receipt")
        ix=torch.unique(indices,sorted=True);changed=(old!=new).flatten().nonzero().flatten()
        if len(changed) and not torch.isin(changed,ix).all():raise ValueError("unreceipted topology mutation")
        if self.packed is not None:
            rebind_after_resets(self.packed,old,new,ix)
            if len(self.packed.indices)/old.numel()>self.threshold:self.dense=self.packed.materialize(new);self.packed=None
        else:
            self.dense.flatten()[ix]=1.
            p=fast_pack(self.dense,new)
            if len(p.indices)/old.numel()<=self.threshold:self.packed=p;self.dense=None
        self.mask_sha=digest(new)

class OneWayResourceState(HybridResourceState):
    """Use validated uniform native initializer, switch packed→dense at most once."""
    def __init__(self,u,mask,threshold=.005):
        if not 0<=threshold<=1 or u.shape!=mask.shape or u.dtype!=torch.float32 or mask.dtype!=torch.bool or not torch.isfinite(u).all():raise ValueError("invalid native resource")
        self.threshold=threshold;self.mask_sha=digest(mask);self.shape=tuple(u.shape)
        v=u.flatten()[0]
        if bool((u.view(torch.int32)==v.view(torch.int32)).all()):
            p=PackedResourceState.__new__(PackedResourceState);p.active=v.expand(u.shape[1]).clone();p.inactive=p.active.clone();p.indices=torch.empty(0,dtype=torch.int64);p.values=torch.empty(0,dtype=torch.float32);p.shape=self.shape;p.mask_sha=self.mask_sha
        else:p=fast_pack(u,mask)
        self.packed=p if len(p.indices)/u.numel()<=threshold else None;self.dense=None if self.packed is not None else u.clone()
    def rebind(self,old,new,indices):
        if digest(old)!=self.mask_sha or old.shape!=self.shape or new.shape!=self.shape or new.dtype!=torch.bool or not len(indices) or int(indices.min())<0 or int(indices.max())>=old.numel():raise ValueError("invalid native topology receipt")
        ix=torch.unique(indices,sorted=True);changed=(old!=new).flatten().nonzero().flatten()
        if len(changed) and not torch.isin(changed,ix).all():raise ValueError("unreceipted topology mutation")
        if self.packed is not None:
            rebind_after_resets(self.packed,old,new,ix)
            if len(self.packed.indices)/old.numel()>self.threshold:self.dense=self.packed.materialize(new);self.packed=None
        else:self.dense.flatten()[ix]=1.
        self.mask_sha=digest(new)
