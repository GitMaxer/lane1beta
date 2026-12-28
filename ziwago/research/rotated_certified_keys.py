"""Research-only deterministic block rotation before packed int4 cue indexing."""
from __future__ import annotations
import math
import torch

def block_rotate(x,group):
    if group not in (8,16,32) or x.shape[-1]%group:raise ValueError("invalid block shape")
    # Fixed pseudorandom signs derived from column index; no learned state.
    idx=torch.arange(x.shape[-1],device=x.device,dtype=torch.int64)
    sign=1.-2.*(((idx*2654435761)^(idx*2246822519>>11))>>13&1).double()
    a=x.double()*sign
    a=a.reshape(*x.shape[:-1],-1,group)
    h=1
    while h<group:
        b=a.reshape(*a.shape[:-1],-1,2,h);u,v=b.unbind(-2)
        a=torch.stack((u+v,u-v),dim=-2).reshape_as(a);h*=2
    return (a/math.sqrt(group)).reshape_as(x)

class RotatedCertifiedKeys:
    def __init__(self,x,group):
        if x.ndim!=2 or len(x)<2 or x.dtype!=torch.float32 or not torch.isfinite(x).all() or group not in (8,16,32) or x.shape[1]%group:raise ValueError("invalid observed group index")
        self.width=x.shape[1];self.group=group
        a=block_rotate(x,group).reshape(len(x),-1,group)
        self.scale=(a.abs().amax(dim=-1)/7).half()
        if not torch.isfinite(self.scale).all():raise ValueError("scale overflow")
        denom=torch.where(self.scale>0,self.scale.double(),torch.ones_like(self.scale.double()))
        q=(a/denom[...,None]).round().clamp(-7,7).to(torch.int8)
        err=(a-q.double()*self.scale.double()[...,None]).norm(dim=-1)
        self.radius=torch.nextafter(err.float(),torch.full_like(err.float(),torch.inf))
        z=(q.reshape(len(x),-1)+8).to(torch.uint8);self.codes=z[:,::2]|(z[:,1::2]<<4)
    def report(self):
        return dict(group=self.group,original_bytes=len(self.codes)*self.width*4,resident_tensor_bytes=self.codes.numel()+self.scale.numel()*2+self.radius.numel()*4,mean_radius=float(self.radius.norm(dim=1).mean()))
    def select(self,q,floor=.9,gap=.1):
        if q.shape!=(self.width,) or q.dtype!=torch.float32 or not torch.isfinite(q).all() or not 0<=floor<=1 or not 0<=gap<=2:raise ValueError("invalid bounded query")
        packed=torch.stack((self.codes&15,self.codes>>4),dim=-1).flatten(1).to(torch.int8)-8
        a=packed.reshape(len(packed),-1,self.group).double()*self.scale.double()[...,None];b=block_rotate(q,self.group).reshape(-1,self.group)
        approx=(a*b).sum((1,2));radii=self.radius.double()@b.norm(dim=-1)
        bound_norm=(a.norm(dim=-1)+self.radius.double()).norm(dim=-1)
        # Standard CPU FP32 dot-product bound, with slack covering bounded double FWHT.
        err=radii+2e-6+self.width*2**-23*float(q.double().norm())*bound_norm
        lo=approx-err;hi=approx+err;i=int(approx.argmax());other=hi.clone();other[i]=-torch.inf
        yes=bool(lo[i]>=floor and lo[i]-other.max()>=gap);no=bool(hi.max()<floor)
        return dict(identity=i if yes else None,status="accept" if yes else "reject" if no else "uncertain",approx_top=i,error_max=float(err.max()))
