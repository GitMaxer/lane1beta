"""Equal-volume conservative diffusion; inference only."""
import math
import torch

class Diffusion:
    def __init__(self,n,edges,device="cpu",dtype=torch.float32):
        if type(n) is not int or n<1 or dtype not in (torch.float32,torch.float64):
            raise ValueError("geometry")
        self.n=n
        groups=[]; used=set(); seen=set()
        for i,j,r in edges:
            key=tuple(sorted((i,j)))
            if type(i) is not int or type(j) is not int or not (0<=i<n and 0<=j<n) or i==j or key in seen or not math.isfinite(r) or r<0:
                raise ValueError("edge")
            seen.add(key)
            if not groups or i in used or j in used:
                groups.append([]); used=set()
            groups[-1].append((i,j,r)); used.update((i,j))
        self.groups=[(torch.tensor([e[0] for e in g],device=device),torch.tensor([e[1] for e in g],device=device),torch.tensor([e[2] for e in g],device=device,dtype=dtype)) for g in groups]
    @torch.no_grad()
    def step(self,field,dt):
        if field.ndim!=2 or field.shape[-1]!=self.n or not math.isfinite(dt) or dt<0:
            raise ValueError("geometry or time")
        x=field.clone()
        if dt==0: return x
        for i,j,r in self.groups:
            a=-.5*torch.expm1(-2*r*dt)
            u,v=x[:,i],x[:,j]
            x[:,i]=(1-a)*u+a*v
            x[:,j]=a*u+(1-a)*v
        return x
