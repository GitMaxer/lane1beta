"""Research-only streaming FD covariance with exact diagonal and label cross.

The diagonal repair is a PSD correction, not an exact covariance or deletion
certificate. Original observations must be retained for authenticated rebuild.
"""
from __future__ import annotations
import math
import torch

class DiagonalRestoredRidge:
    def __init__(self,width,classes,rank,ridge=.1):
        if (type(width) is not int or type(classes) is not int or type(rank) is not int
            or width<1 or classes<2 or not 1<=rank<=width or not math.isfinite(ridge) or ridge<=0):
            raise ValueError("invalid bounded covariance dimensions")
        self.width=width;self.classes=classes;self.rank=rank;self.ridge=float(ridge)
        self.b=torch.empty(0,width,dtype=torch.float64)
        self.diagonal=torch.zeros(width,dtype=torch.float64)
        self.cross=torch.zeros(width,classes,dtype=torch.float64)
        self.n=0;self.total_shrink=0.
    @torch.no_grad()
    def observe(self,x,y):
        if (x.shape!=(self.width,) or y.shape!=(self.classes,) or x.device.type!="cpu" or y.device.type!="cpu"
            or not x.is_floating_point() or not y.is_floating_point()
            or not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all())):
            raise ValueError("finite CPU observation and explicit label required")
        x=x.double();y=y.double()
        self.diagonal+=x.square();self.cross+=x[:,None]*y;self.n+=1
        self.b=torch.cat((self.b,x[None]))
        if len(self.b)>self.rank:
            _,s,v=torch.linalg.svd(self.b,full_matrices=False)
            sq=s.square();delta=float(sq[-1]) if len(sq)>self.rank else 0.;self.total_shrink+=delta
            self.b=(sq[:self.rank]-delta).clamp(min=0).sqrt()[:,None]*v[:self.rank]
    def residual(self):
        r=self.diagonal-self.b.square().sum(0)
        tol=1e-10*max(1.,float(self.diagonal.max()))
        if float(r.min()) < -tol:raise RuntimeError("FD diagonal upper bound violated")
        return r.clamp(min=0.)
    @torch.no_grad()
    def solve(self,mode="restored"):
        if self.n<1 or mode not in ("restored","truncated","diagonal"):raise ValueError("invalid covariance fit")
        if mode=="diagonal":return self.cross/(self.diagonal+self.ridge)[:,None]
        d=(self.residual() if mode=="restored" else torch.zeros_like(self.diagonal))+self.ridge
        c=self.cross/d[:,None];b=self.b
        z=b/d[None,:]
        return c-z.T@torch.linalg.solve(torch.eye(len(b),dtype=torch.float64)+z@b.T,b@c)
    def report(self):
        return dict(n=self.n,rank=self.rank,retained_rows=len(self.b),total_shrink=self.total_shrink,
            tensor_bytes=8*(self.b.numel()+self.diagonal.numel()+self.cross.numel()),
            dense_tensor_bytes=8*(self.width*self.width+self.cross.numel()),
            deletion_supported=False)
