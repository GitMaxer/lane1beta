"""Research-only exact packed resource-state update, existing mask binding."""
from __future__ import annotations
import math,hashlib
import numpy as np
import torch
from .resource_column_archive import HEADER,pack,unpack,digest

class PackedResourceState:
    def __init__(self,u,mask):
        blob=pack(u,mask,modal=True);restored=unpack(blob,mask,hashlib.sha256(blob).hexdigest())
        if not torch.equal(u.view(torch.int32),restored.view(torch.int32)):raise RuntimeError("archive receipt mismatch")
        _,r,c,mode,k,md,_=HEADER.unpack_from(blob)
        if mode:raise ValueError("dense fallback required")
        p=torch.from_numpy(np.frombuffer(blob[HEADER.size:HEADER.size+8*c],dtype="<i4").copy()).reshape(2,c).view(torch.float32)
        self.active=p[0].clone();self.inactive=p[1].clone()
        self.indices=torch.from_numpy(np.frombuffer(blob[HEADER.size+8*c:HEADER.size+8*c+4*k],dtype="<u4").astype(np.int64))
        self.values=torch.from_numpy(np.frombuffer(blob[HEADER.size+8*c+4*k:],dtype="<i4").copy()).view(torch.float32)
        self.shape=(r,c);self.mask_sha=md
    def validate(self,mask):
        if mask.shape!=self.shape or mask.dtype!=torch.bool or digest(mask)!=self.mask_sha:raise ValueError("stale native topology")
    def materialize(self,mask):
        self.validate(mask);a=torch.where(mask,self.active[None,:],self.inactive[None,:]);a.flatten()[self.indices]=self.values
        return a
    def storage(self):return 4*(self.active.numel()+self.inactive.numel()+self.values.numel())+8*self.indices.numel()
    def step(self,pre,dt,gln,mask,*,verify_mask=True):
        if verify_mask:self.validate(mask)
        if pre.shape!=(self.shape[1],) or pre.dtype!=torch.float32 or not torch.isfinite(pre).all() or not math.isfinite(dt) or dt<0 or not math.isfinite(gln):raise ValueError("invalid native resource tick")
        if not dt:return 0
        count=self.active.numel()+self.inactive.numel()+self.values.numel()
        ratio=dt*max(0.,gln)/500.
        for u in (self.active,self.inactive,self.values):
            if 0.<ratio<1e-8:u.add_((1.-u)*(-math.expm1(-ratio))).clamp_(.05,1.)
            else:
                recovery=1.-math.exp(-ratio);u.mul_(1.-recovery).add_(recovery).clamp_(.05,1.)
        if bool(pre.max()>0):
            p=pre.clamp(0,1);self.active.sub_(p,alpha=.15).clamp_(min=.05)
            if len(self.values):
                spent=(pre[self.indices%self.shape[1]]*mask.flatten()[self.indices]).clamp_(0,1)
                self.values.sub_(spent,alpha=.15).clamp_(min=.05)
        if len(self.values):
            chosen=torch.where(mask.flatten()[self.indices],self.active[self.indices%self.shape[1]],self.inactive[self.indices%self.shape[1]])
            keep=self.values.view(torch.int32)!=chosen.view(torch.int32)
            self.indices=self.indices[keep];self.values=self.values[keep]
        return count
