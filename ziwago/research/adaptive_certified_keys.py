"""Research-only mixed-precision cue index; choose using training-key error only."""
from __future__ import annotations
import math
import torch
from .certified_assoc_quant import CertifiedKeys
from .group_certified_keys import GroupCertifiedKeys
from .rotated_certified_keys import RotatedCertifiedKeys,block_rotate

class AdaptiveCertifiedKeys:
    def __init__(self,x,cap=.08):
        if x.ndim!=2 or len(x)<2 or x.shape[1]%32 or x.dtype!=torch.float32 or not torch.isfinite(x).all() or not 0<cap<1:raise ValueError("invalid adaptive index")
        self.width=x.shape[1];self.count=len(x);self.cap=float(cap);self.parts=[]
        candidates={}
        for g in (32,16):
            for mode,cls in (("plain",GroupCertifiedKeys),("rot",RotatedCertifiedKeys)):
                candidates[(mode,g)]=cls(x,g)
        glob=CertifiedKeys(x,8);chosen={}
        for i in range(len(x)):
            opt=None
            for g in (32,16):
                rs=[(float(candidates[(m,g)].radius[i].norm()),m) for m in ("plain","rot")]
                err,m=min(rs)
                if err<=cap:opt=(m,g);break
            if opt is None:opt=("global",0)
            chosen.setdefault(opt,[]).append(i)
        for (m,g),ids in sorted(chosen.items()):
            ix=torch.tensor(ids,dtype=torch.int32)
            c=glob if m=="global" else candidates[(m,g)]
            self.parts.append((m,g,ix,c.codes[ix.long()].clone(),c.scale[ix.long()].clone(),(c.radii if m=="global" else c.radius)[ix.long()].clone()))
    def report(self):
        return dict(cap=self.cap,original_bytes=self.count*self.width*4,resident_tensor_bytes=sum(t.numel()*t.element_size() for p in self.parts for t in p[2:]),partition_counts={f"{m}{g}":len(ix) for m,g,ix,*_ in self.parts})
    def bounds(self,q):
        if q.shape!=(self.width,) or q.dtype!=torch.float32 or not torch.isfinite(q).all():raise ValueError("invalid bounded query")
        lo=torch.empty(self.count,dtype=torch.float64);hi=lo.clone();approx=lo.clone();n=float(q.double().norm())
        for m,g,ix,code,scale,radius in self.parts:
            if m=="global":
                a=code.double()*scale.double()[:,None];b=q.double();z=a@b;rn=radius.double();err=rn*n+2e-6+self.width*2**-23*n*(a.norm(dim=-1)+rn)
            else:
                packed=torch.stack((code&15,code>>4),dim=-1).flatten(1).to(torch.int8)-8
                a=packed.reshape(len(ix),-1,g).double()*scale.double()[...,None]
                b=(block_rotate(q,g) if m=="rot" else q.double()).reshape(-1,g)
                z=(a*b).sum((1,2));rn=radius.double()
                err=rn@b.norm(dim=-1)+2e-6+self.width*2**-23*n*(a.norm(dim=-1)+rn).norm(dim=-1)
            lo[ix.long()]=z-err;hi[ix.long()]=z+err;approx[ix.long()]=z
        return lo,hi,approx
    def select(self,q,floor=.9,gap=.1):
        if not 0<=floor<=1 or not 0<=gap<=2:raise ValueError("invalid thresholds")
        lo,hi,approx=self.bounds(q);i=int(approx.argmax());other=hi.clone();other[i]=-torch.inf
        yes=bool(lo[i]>=floor and lo[i]-other.max()>=gap);no=bool(hi.max()<floor)
        return dict(identity=i if yes else None,status="accept" if yes else "reject" if no else "uncertain",approx_top=i,error_max=float(((hi-lo)*.5).max()))
