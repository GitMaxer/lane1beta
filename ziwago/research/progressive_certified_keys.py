"""Research-only 4-bit coarse + 2-bit ternary residual certificates."""
from __future__ import annotations
import math
import torch

class ProgressiveCertifiedKeys:
    def __init__(self,x,group=32):
        if x.ndim!=2 or len(x)<2 or x.dtype!=torch.float32 or not torch.isfinite(x).all() or group not in (16,32) or x.shape[1]%group:raise ValueError("invalid observed index")
        self.width=x.shape[1];self.group=group;a=x.double().reshape(len(x),-1,group)
        self.scale=(a.abs().amax(dim=-1)/7).half()
        if not torch.isfinite(self.scale).all():raise ValueError("scale overflow")
        denom=torch.where(self.scale>0,self.scale.double(),torch.ones_like(self.scale.double()))
        q=(a/denom[...,None]).round().clamp(-7,7).to(torch.int8)
        base=q.double()*self.scale.double()[...,None];residual=a-base
        if bool((residual.norm(dim=-1)>self._coarse_radius()).any()):raise ValueError("coarse analytic radius exceeded")
        max_abs=residual.abs().amax(dim=-1)
        # Pick ternary residual scale on the stored key only, with half-rounded
        # scale used during both training and retrieval. No reserve fitting.
        best=torch.full_like(max_abs,torch.inf);self.res_scale=torch.zeros_like(self.scale);rq=torch.zeros_like(q)
        for frac in (.35,.5,.65,.8,1.):
            s=(max_abs*frac).half();d=torch.where(s>0,s.double(),torch.ones_like(s.double()))
            cand=(residual/d[...,None]).round().clamp(-1,1).to(torch.int8)
            e=(residual-cand.double()*s.double()[...,None]).square().sum(-1);take=e<best
            best=torch.where(take,e,best);self.res_scale=torch.where(take,s,self.res_scale);rq=torch.where(take[...,None],cand,rq)
        err=(residual-rq.double()*self.res_scale.double()[...,None]).norm(dim=-1)
        self.radius=torch.nextafter(err.float(),torch.full_like(err.float(),torch.inf))
        z=(q.reshape(len(x),-1)+8).to(torch.uint8);self.codes=z[:,::2]|(z[:,1::2]<<4)
        r=(rq.reshape(len(x),-1)+1).to(torch.uint8)
        self.res_codes=r[:,::4]|(r[:,1::4]<<2)|(r[:,2::4]<<4)|(r[:,3::4]<<6)
    def _coarse_radius(self):
        # Bound nearest quantization and saturation with FP16-rounded max/7;
        # subnormal slack accounts for finite half-scale rounding.
        return (.5*self.scale.double()+7*2**-24)*math.sqrt(self.group)
    def report(self):
        coarse=self.codes.numel()+self.scale.numel()*2
        full=coarse+self.res_codes.numel()+self.res_scale.numel()*2+self.radius.numel()*4
        return dict(group=self.group,original_bytes=len(self.codes)*self.width*4,resident_tensor_bytes=full,coarse_tensor_bytes=coarse,refined_mean_radius=float(self.radius.norm(dim=1).mean()))
    def _bounds(self,q,refine):
        packed=torch.stack((self.codes&15,self.codes>>4),dim=-1).flatten(1).to(torch.int8)-8
        a=packed.reshape(len(packed),-1,self.group).double()*self.scale.double()[...,None]
        if refine:
            z=torch.stack(tuple((self.res_codes>>s)&3 for s in (0,2,4,6)),dim=-1).flatten(1).to(torch.int8)-1
            a+=z.reshape_as(a).double()*self.res_scale.double()[...,None];rn=self.radius.double()
        else:rn=self._coarse_radius()
        b=q.double().reshape(-1,self.group);approx=(a*b).sum((1,2))
        err=rn@b.norm(dim=-1)+2e-6+self.width*2**-23*float(q.double().norm())*(a.norm(dim=-1)+rn).norm(dim=-1)
        return approx-err,approx+err,approx
    def select(self,q,floor=.9,gap=.1):
        if q.shape!=(self.width,) or q.dtype!=torch.float32 or not torch.isfinite(q).all() or not 0<=floor<=1 or not 0<=gap<=2:raise ValueError("invalid bounded query")
        for stage in (False,True):
            lo,hi,approx=self._bounds(q,stage);i=int(approx.argmax());other=hi.clone();other[i]=-torch.inf
            yes=bool(lo[i]>=floor and lo[i]-other.max()>=gap);no=bool(hi.max()<floor)
            if yes or no or stage:return dict(identity=i if yes else None,status="accept" if yes else "reject" if no else "uncertain",approx_top=i,error_max=float(((hi-lo)*.5).max()),refined=stage)
