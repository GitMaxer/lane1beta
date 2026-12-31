"""One convex projection with full-vocabulary and explicitly paired rows."""
import torch
from experiments.knowledge_core_unification.purple_vsa2_global_margin_credit_p250.solver import Solver,Plan
class MixedSolver(Solver):
 def __init__(self,X,targets,n,*,paired=None,max_active=64,iterations=2048):
  super().__init__(X,targets,n,max_active=max_active,iterations=iterations);self.paired={} if paired is None else dict(paired)
  for i,r in self.paired.items():
   if type(i) is not int or type(r) is not int or not 0<=i<len(self.X) or not 0<=r<n or r==int(self.targets[i]):raise ValueError('invalid fixed pair')
 def margins(self,s):
  m=super().margins(s)
  for i,r in self.paired.items():m[i]=s[i,self.targets[i]]-s[i,r]
  return m
 def project_scores(self,s,x,e,gain):
  s=s.detach().double();x=x.detach().double();e=e.detach().double();g=float(gain)
  if not torch.isfinite(x).all() or not torch.isfinite(e).all() or not torch.isfinite(torch.tensor(g)) or g<0 or x.shape!=(self.X.shape[1],) or e.shape!=(self.n,):raise ValueError('invalid local gradient')
  floor=self.margins(s);row=torch.arange(len(self.X),device=s.device);base=(self.X@x)[:,None]*e[None,:]*g;g2=float(x.square().sum()*e.square().sum())*g*g
  if g2==0:return Plan((),(),1.,0.,True,0.,0)
  pairs=[];co=torch.zeros(0,dtype=s.dtype,device=s.device);pred=s+base;K=torch.zeros((0,0),dtype=s.dtype,device=s.device);b0=co
  for iteration in range(1,self.max_active+2):
   diff=pred[row,self.targets,None]-pred-floor[:,None];diff[row,self.targets]=torch.inf
   for i,r in self.paired.items():
    value=diff[i,r].clone();diff[i].fill_(torch.inf);diff[i,r]=value
   vals,rivals=diff.min(dim=1);residual=float(vals.min())
   if residual>=-1e-8:
    n2=g2+float(2*(co@b0)+co@K@co);feasible=n2>=-1e-8 and n2<=g2+max(1e-8,g2*1e-6);norm=max(0.,n2)**.5 if feasible else 0.
    return Plan(tuple(pairs),tuple(map(float,co)),norm/max(g2**.5,1e-30),norm,feasible,residual,iteration)
   new=[(i,int(rivals[i])) for i in range(len(self.X)) if float(vals[i])<-1e-8 and (i,int(rivals[i])) not in pairs]
   if not new or len(pairs)+len(new)>self.max_active:break
   pairs.extend(new);co=torch.cat((co,torch.zeros(len(new),dtype=s.dtype,device=s.device)));idx=torch.as_tensor([i for i,_ in pairs],device=s.device);t=self.targets[idx];r=torch.as_tensor([j for _,j in pairs],device=s.device);Ddot=(t[:,None]==t).double()-(t[:,None]==r).double()-(r[:,None]==t).double()+(r[:,None]==r).double();K=self.Kx[idx[:,None],idx[None,:]]*Ddot;b0=base[idx,t]-base[idx,r];b=s[idx,t]-s[idx,r]-floor[idx]+b0
   for _ in range(self.iterations):
    prev=co.clone()
    for j in range(len(pairs)):co[j]=max(0.,float(co[j]-(b[j]+K[j]@co)/K[j,j]))
    if float((co-prev).abs().max())<1e-11:break
   pred=s+base
   for j,(i,rival) in enumerate(pairs):
    v=self.Kx[:,i]*co[j];pred[:,int(self.targets[i])]+=v;pred[:,rival]-=v
  return Plan(tuple(pairs),tuple(map(float,co)),0.,0.,False,residual,iteration)
