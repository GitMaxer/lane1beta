"""Research-only exact effective weight from a trusted resource archive, no resident dense resource."""
from __future__ import annotations
import hashlib,math
import numpy as np
import torch
from .resource_column_archive import HEADER,MAGIC,digest,unpack
class ResourceDrivePlan:
    def __init__(self,blob,mask,expected_sha):
        # Validate all bytes once (temporary exact resource, not retained).
        u=unpack(blob,mask,expected_sha)
        if bool((u<=0).any()):raise ValueError("nonpositive native resource cannot preserve signed-zero semantics")
        _,r,c,mode,k,md,_=HEADER.unpack_from(blob)
        if mode:raise ValueError("dense archive is not a factor plan")
        body=blob[HEADER.size:];p=torch.from_numpy(np.frombuffer(body[:8*c],dtype="<i4").copy()).reshape(2,c)
        self.active=p[0].view(torch.float32).clone();ix=np.frombuffer(body[8*c:8*c+4*k],dtype="<u4").astype(np.int64)
        ids=torch.from_numpy(ix);values=torch.from_numpy(np.frombuffer(body[8*c+4*k:],dtype="<i4").copy()).view(torch.float32)
        keep=mask.detach().cpu().flatten()[ids];self.indices=ids[keep].clone();self.values=values[keep].clone()
        self.shape=(r,c);self.mask_sha=md
    def bytes(self):return self.active.numel()*4+self.indices.numel()*8+self.values.numel()*4
    def weight(self,slow,fast,mask,gain,*,verify_mask=True):
        if slow.shape!=self.shape or fast.shape!=self.shape or mask.shape!=self.shape or mask.dtype!=torch.bool or slow.dtype!=torch.float32 or fast.dtype!=slow.dtype or not math.isfinite(gain) or (verify_mask and digest(mask)!=self.mask_sha):raise ValueError("native drive binding mismatch")
        if slow.device.type!="cpu" or fast.device.type!="cpu" or mask.device.type!="cpu":raise ValueError("CPU plan only")
        b=slow.clone().add_(fast).mul_(mask);v=b.flatten()[self.indices].clone().mul_(self.values)
        b.mul_(self.active[None,:]);b.flatten()[self.indices]=v;b.mul_(gain);return b
    def drive(self,x,slow,fast,mask,gain,*,verify_mask=True):
        if x.ndim not in (1,2) or x.shape[-1]!=self.shape[1] or x.dtype!=torch.float32 or not torch.isfinite(x).all():raise ValueError("invalid native input")
        x=torch.where(x.abs()>1e-6,x,torch.zeros_like(x));w=self.weight(slow,fast,mask,gain,verify_mask=verify_mask)
        if x.ndim==2 and x.shape[1]>=32:
            active=(x!=0).any(0);n=int(active.sum())
            if not n:return torch.zeros(x.shape[0],self.shape[0],dtype=x.dtype)
            if n<int(.35*x.shape[1]):
                ix=active.nonzero().flatten();return x.index_select(1,ix)@w.index_select(1,ix).T
        return x@w.T
