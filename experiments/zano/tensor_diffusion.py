"""Canonical symmetric positive diffusion, inference only."""
import math
import torch
from graph_chemistry import canonical_groups,_schedule

class Diffusion:
    def __init__(self,n,edges,device="cpu",dtype=torch.float32):
        if type(n) is not int or n<1 or dtype not in (torch.float32,torch.float64):
            raise ValueError("geometry")
        self.n=n
        sample=torch.empty((),device=device,dtype=dtype)
        self.device=sample.device; self.dtype=dtype
        groups=[]
        for g in canonical_groups(n,edges):
            r=torch.tensor([e[2] for e in g],device=device,dtype=dtype)
            if not bool(torch.isfinite(r).all()):
                raise ValueError("rate overflow")
            groups.append((torch.tensor([e[0] for e in g],device=device),
                           torch.tensor([e[1] for e in g],device=device),r))
        self._groups=tuple(groups)
        self._schedule=_schedule(self._groups)
        self._one_ms=tuple((i,j,self._alpha(r,f)) for (i,j,r),f in self._schedule)

    @staticmethod
    def _alpha(r,h):
        product=torch.where(r==0,torch.zeros_like(r),r*h)
        return -.5*torch.expm1(-2*product)

    def _geometry(self,field,dt,substeps):
        if field.ndim!=2 or field.shape[-1]!=self.n or field.dtype!=self.dtype or field.device!=self.device or not math.isfinite(dt) or dt<0 or type(substeps) is not int or substeps<1:
            raise ValueError("geometry, time or substeps")

    @torch.no_grad()
    def _step_validated(self,field,dt,substeps=1):
        """Trusted values. Caller must check input/output at its commit boundary."""
        self._geometry(field,dt,substeps)
        x=field.clone()
        if dt==0: return x
        schedule=self._one_ms if dt==1 and substeps==1 else tuple(
            (i,j,self._alpha(r,(dt/substeps)*f)) for (i,j,r),f in self._schedule)
        for _ in range(substeps):
            for i,j,a in schedule:
                u,v=x[:,i],x[:,j]
                x[:,i]=(1-a)*u+a*v
                x[:,j]=a*u+(1-a)*v
        return x

    @torch.no_grad()
    def step(self,field,dt,*,substeps=1):
        self._geometry(field,dt,substeps)
        if not bool((torch.isfinite(field)&(field>=0)).all()):
            raise ValueError("invalid field")
        x=self._step_validated(field,dt,substeps)
        if not bool((torch.isfinite(x)&(x>=0)).all()):
            raise ValueError("diffusion overflow")
        return x
