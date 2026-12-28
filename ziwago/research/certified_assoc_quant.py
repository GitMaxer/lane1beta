"""Research-only bounded int4/int8 approximate cue index, abstain on uncertainty.

Error radii bind original training rows at construction. No original keys retained
by this index; caller persists any separately required exact fallback.
"""
from __future__ import annotations
import torch

class CertifiedKeys:
    def __init__(self,x,bits):
        if x.ndim!=2 or len(x)<2 or x.shape[1]<2 or x.dtype!=torch.float32 or not torch.isfinite(x).all() or bits not in (4,8):raise ValueError("invalid observed key index")
        self.bits=bits;self.width=x.shape[1];qmax=2**(bits-1)-1
        self.scale=x.abs().amax(dim=1)/qmax
        if not (self.scale>0).all():raise ValueError("blank key")
        q=(x/self.scale[:,None]).round().clamp(-qmax,qmax).to(torch.int8)
        self.radii=(x.double()-q.double()*self.scale.double()[:,None]).norm(dim=1)
        if bits==4:
            z=(q+8).to(torch.uint8)
            if self.width%2:z=torch.cat((z,torch.zeros(len(z),1,dtype=torch.uint8)),1)
            self.codes=z[:,::2]|(z[:,1::2]<<4)
        else:self.codes=q
    def unpack(self):
        if self.bits==8:return self.codes
        z=torch.stack((self.codes&15,self.codes>>4),dim=-1).flatten(1)[:,:self.width]
        return z.to(torch.int8)-8
    def report(self):
        return dict(bits=self.bits,original_bytes=len(self.codes)*self.width*4,resident_tensor_bytes=self.codes.numel()*self.codes.element_size()+self.scale.numel()*4+self.radii.numel()*8)
    def select(self,q,floor=.9,gap=.1):
        if q.shape!=(self.width,) or q.dtype!=torch.float32 or not torch.isfinite(q).all() or not 0<=floor<=1 or not 0<=gap<=2:raise ValueError("invalid bounded query")
        approx=(self.unpack().double()*self.scale.double()[:,None])@q.double()
        # Conservative roundoff slack for reference fp32 dot product and
        # construction of double bound; not a cross-device compiler guarantee.
        eps=2e-6+self.width*2**-23*float(q.double().norm())*(float(self.scale.max())*2**(self.bits-1)*self.width**.5+float(self.radii.max()))
        err=self.radii*float(q.double().norm())+eps;lo=approx-err;hi=approx+err
        i=int(approx.argmax());other=hi.clone();other[i]=-torch.inf
        yes=bool(lo[i]>=floor and lo[i]-other.max()>=gap)
        no=bool(hi.max()<floor)
        return dict(identity=i if yes else None,status="accept" if yes else "reject" if no else "uncertain",approx_top=i,error_max=float(err.max()))
