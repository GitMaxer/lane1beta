"""Research-only compact native CA3 weight proposal and conservative recurrence certificate."""
from __future__ import annotations
import torch

class QuantizedWeight:
    def __init__(self,w,bits):
        if w.ndim!=2 or w.shape[0]!=w.shape[1] or w.shape[1]%2 or w.dtype!=torch.float32 or not torch.isfinite(w).all() or w.diag().count_nonzero() or bits not in (4,8):raise ValueError("invalid bounded native weight")
        self.bits=bits;self.width=w.shape[1];m=2**(bits-1)-1
        self.scale=w.abs().amax(dim=1)/m;den=torch.where(self.scale>0,self.scale,torch.ones_like(self.scale))
        q=(w/den[:,None]).round().clamp(-m,m).to(torch.int8)
        self.radius=(w.double()-q.double()*self.scale.double()[:,None]).norm(dim=1)
        if bits==4:
            z=(q+8).to(torch.uint8);self.codes=z[:,::2]|(z[:,1::2]<<4)
        else:self.codes=q
    def unpack(self):
        if self.bits==8:q=self.codes
        else:q=torch.stack((self.codes&15,self.codes>>4),dim=-1).flatten(1).to(torch.int8)-8
        return q.float()*self.scale[:,None]
    def bytes(self):return self.codes.numel()+4*self.scale.numel()+8*self.radius.numel()

def certify(cue,auto,assoc,seq,steps,cue_gain=.1):
    """Bound comparison against original FP32 CPU recurrence, no original W held.

    Includes quantization residual and conservative FP32 roundoff slack. False
    means uncertain, not that any bit is actually wrong. This is not a GPU
    kernel/compiler guarantee; the caller checks observed native parity.
    """
    aw=auto.unpack();bw=assoc.unpack()
    if cue.ndim!=2 or cue.shape[1]!=auto.width or assoc.width!=auto.width or seq.shape!=aw.shape or steps<2 or not torch.isfinite(cue).all() or not torch.isfinite(seq).all():raise ValueError("invalid native recurrence")
    a=cue.clone();err=torch.zeros_like(cue,dtype=torch.float64);c=cue.double();cn=c.norm(dim=1,keepdim=True);ad=aw.double().abs();bd=bw.double().abs();sd=seq.double().abs()
    # Row residuals refer to double q*scale; include FP32 unpack rounding.
    ar=auto.radius+auto.width*2**-23*aw.double().norm(dim=1);br=assoc.radius+assoc.width*2**-23*bw.double().norm(dim=1)
    g=auto.width*2**-23;d=cue@bw.T
    for _ in range(steps):
        rec=a@aw.T;s=a@seq.T;z=2.*rec+.35*s+2.*d+cue_gain*cue
        aa=a.double().abs();bound_a=aa+err
        # Real-valued reconstruction difference plus both FP32 recurrence roundoffs.
        drive=2.*(err@ad.T+bound_a.norm(dim=1,keepdim=True)*ar)+.35*(err@sd.T)+2.*cn*br
        mag=2.*(bound_a@ad.T+bound_a.norm(dim=1,keepdim=True)*ar)+.35*(bound_a@sd.T)+2.*(c.abs()@bd.T+cn*br)+abs(cue_gain)*c.abs()
        drive=drive+4*g*mag+2e-6
        zd=z.double();lower=zd-drive;upper=zd+drive
        next_a=torch.tanh(z)
        lo=torch.tanh(lower);hi=torch.tanh(upper)
        err=torch.maximum((next_a.double()-lo).abs(),(hi-next_a.double()).abs())+2e-6
        err=err.clamp_max(2.)
        a=next_a
    pred=(a>0)
    certain=((lower>0)|(upper<0)).all(dim=1)
    return dict(pred=pred,certified=certain,certified_bits=((lower>0)|(upper<0)).sum(dim=1),bound_max=drive.max(dim=1).values)
