"""Non-decreasing true target-vs-all-current-rivals margin, sparse dual active set.

Uses only previously observed physical feature rows and present native W.
No inference score override; no stored targets for new inputs.
"""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class Plan:
    pairs: tuple
    coefficients: tuple
    ratio: float
    norm: float
    feasible: bool
    residual: float
    iterations: int

class Solver:
    def __init__(self,X,targets,n,*,max_active=48,iterations=512):
        self.X=X.detach().double().contiguous()
        self.targets=torch.as_tensor(targets,dtype=torch.long,device=X.device)
        if self.X.ndim!=2 or len(self.X)!=len(self.targets) or not len(self.X) or n<2 or bool((self.X.norm(dim=1)<=1e-12).any()) or bool(((self.targets<0)|(self.targets>=n)).any()):raise ValueError('invalid observed feature basis')
        self.n=int(n);self.Kx=self.X@self.X.T;self.max_active=max_active;self.iterations=iterations
    def margins(self,s):
        if s.shape!=(len(self.X),self.n) or not torch.isfinite(s).all():raise ValueError('invalid observed score panel')
        d=s.clone();d[torch.arange(len(self.X),device=s.device),self.targets]=-torch.inf
        return s[torch.arange(len(self.X),device=s.device),self.targets]-d.max(dim=1).values
    def score_panel(self,W):
        return self.X.to(W)@W
    def project(self,W,x,e,gain):
        return self.project_scores(self.score_panel(W),x,e,gain)
    def project_scores(self,s,x,e,gain):
        s=s.detach().double();x=x.detach().double();e=e.detach().double();g=float(gain)
        if not torch.isfinite(x).all() or not torch.isfinite(e).all() or not torch.isfinite(torch.tensor(g)) or g<0 or x.shape!=(self.X.shape[1],) or e.shape!=(self.n,):raise ValueError('invalid local gradient')
        floor=self.margins(s);row=torch.arange(len(self.X),device=s.device);base=(self.X@x)[:,None]*e[None,:]*g;g2=float(x.square().sum()*e.square().sum())*g*g
        if g2==0:return Plan((),(),1.,0.,True,0.,0)
        pairs=[];co=torch.zeros(0,dtype=s.dtype,device=s.device);pred=s+base;K=torch.zeros((0,0),dtype=s.dtype,device=s.device);b0=co
        for iteration in range(1,self.max_active+2):
            diff=pred[row,self.targets,None]-pred-floor[:,None];diff[row,self.targets]=torch.inf;vals,rivals=diff.min(dim=1);residual=float(vals.min())
            if residual>=-1e-8:
                n2=g2+float(2*(co@b0)+co@K@co)
                feasible=n2>=-1e-8 and n2<=g2+max(1e-8,g2*1e-6)
                norm=max(0.,n2)**.5 if feasible else 0.
                return Plan(tuple(pairs),tuple(map(float,co)),norm/max(g2**.5,1e-30),norm,feasible,residual,iteration)
            new=[(i,int(rivals[i])) for i in range(len(self.X)) if float(vals[i])<-1e-8 and (i,int(rivals[i])) not in pairs]
            if not new or len(pairs)+len(new)>self.max_active:break
            pairs.extend(new);co=torch.cat((co,torch.zeros(len(new),dtype=s.dtype,device=s.device)))
            idx=torch.as_tensor([i for i,_ in pairs],device=s.device);t=self.targets[idx];r=torch.as_tensor([j for _,j in pairs],device=s.device)
            Ddot=(t[:,None]==t).double()-(t[:,None]==r).double()-(r[:,None]==t).double()+(r[:,None]==r).double()
            K=self.Kx[idx[:,None],idx[None,:]]*Ddot
            b0=base[idx,t]-base[idx,r];b=s[idx,t]-s[idx,r]-floor[idx]+b0
            for _ in range(self.iterations):
                prev=co.clone()
                for j in range(len(pairs)):co[j]=max(0.,float(co[j]-(b[j]+K[j]@co)/K[j,j]))
                if float((co-prev).abs().max())<1e-11:break
            pred=s+base
            for j,(i,rival) in enumerate(pairs):
                v=self.Kx[:,i]*co[j];pred[:,int(self.targets[i])]+=v;pred[:,rival]-=v
        return Plan(tuple(pairs),tuple(map(float,co)),0.,0.,False,residual,iteration)
    def apply(self,W,x,e,gain,plan):
        """One bounded tile commit; callers must separately validate actual margins."""
        if not plan.feasible:return (0.,0.)
        rows=max(1,(4<<20)//(W.element_size()*W.size(1)));applied=[]
        for start in range(0,W.size(0),rows):
            tile=W[start:start+rows];prior=tile.clone();delta=torch.outer(x[start:start+rows].to(W),e.to(W))*float(gain)
            for (i,rival),co in zip(plan.pairs,plan.coefficients):
                if co:
                    v=self.X[i,start:start+len(tile)].to(W);delta[:,int(self.targets[i])].add_(v,alpha=co);delta[:,rival].add_(v,alpha=-co)
            tile.add_(delta);applied.append((tile-prior).norm())
        return plan.norm,float(torch.stack(applied).norm())
