"""Research-only chunked exact-to-FP64-tolerance sparse affine event receipt.

Native physical ticks and coefficient extraction remain unchanged. A chunk's
last reset suppresses earlier events; surviving events share one log clock.
"""
from __future__ import annotations
import torch

class ChunkedEligibilityReceipt:
    def __init__(self,width):
        if type(width) is not int or width<1:raise ValueError("invalid width")
        self.width=width;self.clock=0.;self.steps=0
        self.reset=torch.zeros(width,dtype=torch.bool);self.columns=torch.empty(0,dtype=torch.int64);self.times=torch.empty(0,dtype=torch.float64);self.values=torch.empty(0,dtype=torch.float64)
        self.additions=self.resets=self.peak_chunk_bytes=0
    @torch.no_grad()
    def add(self,a,b,rho):
        if (a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=self.width or not len(a) or rho.shape!=(len(a),)
            or any(t.dtype!=torch.float64 or t.device.type!="cpu" for t in (a,b,rho))
            or not bool(torch.isfinite(b).all() and torch.isfinite(rho).all() and (rho>0).all() and (rho<=1).all() and ((a==0)|(a==rho[:,None])).all())):raise ValueError("invalid chunk affine receipt")
        n=len(a);clock=torch.cumsum(torch.log(rho),0)+self.clock;rows=torch.arange(n,dtype=torch.int64)[:,None]
        reset=a==0;latest=torch.where(reset,rows,-1).amax(0);mask=latest>=0
        self.reset|=mask;keep=~mask[self.columns];self.columns=self.columns[keep];self.times=self.times[keep];self.values=self.values[keep]
        nonzero=b!=0;self.additions+=int(nonzero.sum());self.resets+=int(reset.sum())
        ix=(nonzero & (rows>=latest[None,:])).nonzero()
        self.columns=torch.cat((self.columns,ix[:,1]));self.times=torch.cat((self.times,clock[ix[:,0]]));self.values=torch.cat((self.values,b[ix[:,0],ix[:,1]]))
        self.clock=float(clock[-1]);self.steps+=n;self.peak_chunk_bytes=max(self.peak_chunk_bytes,(a.numel()+b.numel()+rho.numel())*8)
    @torch.no_grad()
    def endpoint(self,initial=None):
        out=torch.zeros(self.width,dtype=torch.float64) if initial is None else initial.double().clone()
        if out.shape!=(self.width,) or not bool(torch.isfinite(out).all()):raise ValueError("invalid initial")
        out*=torch.exp(torch.tensor(self.clock,dtype=torch.float64));out[self.reset]=0.
        out.scatter_add_(0,self.columns,self.values*torch.exp(self.clock-self.times))
        return out
    def report(self):
        n=len(self.columns)
        return dict(steps=self.steps,additions=self.additions,resets=self.resets,surviving_events=n,resident_receipt_bytes=self.width+n*24+8,
                    portable_receipt_bytes=(self.width+7)//8+n*20+8,peak_input_chunk_bytes=self.peak_chunk_bytes,dense_tick_coeff_bytes=self.steps*self.width*16)
