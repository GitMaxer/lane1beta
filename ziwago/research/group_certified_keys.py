"""Packed signed four-bit groups with per-group residual bounds."""
from __future__ import annotations
import torch

class GroupCertifiedKeys:
    def __init__(self,x,group):
        if x.ndim!=2 or len(x)<2 or x.dtype!=torch.float32 or not torch.isfinite(x).all() or group not in (8,16,32) or x.shape[1]%group:raise ValueError("invalid observed group index")
        self.width=x.shape[1];self.group=group;a=x.reshape(len(x),-1,group)
        self.scale=(a.abs().amax(dim=-1)/7).half()
        if not torch.isfinite(self.scale).all():raise ValueError("scale overflow")
        denom=torch.where(self.scale>0,self.scale.float(),torch.ones_like(self.scale.float()))
        q=(a/denom[...,None]).round().clamp(-7,7).to(torch.int8)
        err=(a.double()-q.double()*self.scale.double()[...,None]).norm(dim=-1)
        self.radius=torch.nextafter(err.float(),torch.full_like(err.float(),torch.inf))
        z=(q.reshape(len(x),-1)+8).to(torch.uint8);self.codes=z[:,::2]|(z[:,1::2]<<4)
    def report(self):
        return dict(group=self.group,original_bytes=len(self.codes)*self.width*4,resident_tensor_bytes=self.codes.numel()+self.scale.numel()*2+self.radius.numel()*4)
    def select(self,q,floor=.9,gap=.1):
        if q.shape!=(self.width,) or q.dtype!=torch.float32 or not torch.isfinite(q).all() or not 0<=floor<=1 or not 0<=gap<=2:raise ValueError("invalid bounded query")
        packed=torch.stack((self.codes&15,self.codes>>4),dim=-1).flatten(1).to(torch.int8)-8
        a=packed.reshape(len(packed),-1,self.group).double()*self.scale.double()[...,None];b=q.double().reshape(-1,self.group)
        approx=(a*b).sum((1,2))
        radii=self.radius.double()@b.norm(dim=-1)
        bound_norm=(a.norm(dim=-1)+self.radius.double()).norm(dim=-1)
        err=radii+2e-6+self.width*2**-23*float(q.double().norm())*bound_norm
        lo=approx-err;hi=approx+err;i=int(approx.argmax());other=hi.clone();other[i]=-torch.inf
        yes=bool(lo[i]>=floor and lo[i]-other.max()>=gap);no=bool(hi.max()<floor)
        return dict(identity=i if yes else None,status="accept" if yes else "reject" if no else "uncertain",approx_top=i,error_max=float(err.max()))
