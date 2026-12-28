"""Research-only sparse lazy affine local-credit receipts."""
from __future__ import annotations
import math
import torch

class SparseEligibilityReceipt:
    """Common exponential decay, sparse additions and explicit zero resets.

    The native clock is still executed; only trace arithmetic is deferred.
    Per-column event log keeps only additions surviving its latest reset.
    """
    def __init__(self,width):
        if type(width) is not int or width<1:raise ValueError("invalid width")
        self.value=torch.zeros(width,dtype=torch.float64);self.version=torch.zeros_like(self.value)
        self.reset_seen=torch.zeros(width,dtype=torch.bool);self.events=[[] for _ in range(width)]
        self.clock=0.;self.steps=0;self.additions=0;self.resets=0;self.modified=0
    def add(self,a,b,rho):
        if (a.shape!=self.value.shape or b.shape!=self.value.shape or a.dtype!=torch.float64 or b.dtype!=torch.float64
            or not math.isfinite(rho) or not 0<rho<=1 or not torch.isfinite(b).all() or not bool(((a==0)|(a==rho)).all())):raise ValueError("invalid affine receipt")
        self.clock+=math.log(rho);self.steps+=1
        reset=a==0;nonzero=b!=0;self.resets+=int(reset.sum());self.additions+=int(nonzero.sum())
        changed=(reset&(self.value!=0))|nonzero;idx=changed.nonzero().flatten();self.modified+=len(idx)
        if len(idx):
            carry=self.value[idx]*torch.exp(self.clock-self.version[idx])
            self.value[idx]=torch.where(reset[idx],torch.zeros_like(carry),carry)+b[idx];self.version[idx]=self.clock
        for i in reset.nonzero().flatten().tolist():
            self.events[i].clear();self.reset_seen[i]=True
        for i in nonzero.nonzero().flatten().tolist():self.events[i].append((self.clock,float(b[i])))
    def endpoint(self):
        return self.value*torch.exp(self.clock-self.version)
    def materialize_receipt(self,initial=None):
        out=torch.zeros_like(self.value) if initial is None else initial.double().clone()
        if out.shape!=self.value.shape or not torch.isfinite(out).all():raise ValueError("invalid initial")
        for i,events in enumerate(self.events):
            out[i]=0. if self.reset_seen[i] else float(out[i])*math.exp(self.clock)
            out[i]+=sum(v*math.exp(self.clock-t) for t,v in events)
        return out
    def report(self):
        n=sum(len(v) for v in self.events)
        # logical portable payload: 8-byte clock + 8-byte value per event,
        # explicit column id and reset bit; excludes Python object overhead.
        return dict(steps=self.steps,additions=self.additions,resets=self.resets,modified_positions=self.modified,surviving_events=n,lazy_state_bytes=16*len(self.value)+8,receipt_bytes=8+len(self.value)*5+n*16,dense_tick_coeff_bytes=self.steps*len(self.value)*16)
