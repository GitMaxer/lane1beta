"""Context contrast in common complementary 24D role block."""
import math,torch
import torch.nn.functional as F
def unit(x):
 n=x.norm()
 if float(n)<=1e-6:raise ValueError('degenerate source context contrast')
 return x/n
def block(role):
 assert role in ('giver','receiver')
 return slice(24,48)if role=='giver'else slice(0,24)
def contrast(res,role,mu,mode):
 assert res.shape==(64,)and mu.shape==(24,)and res.dtype==mu.dtype==torch.float32 and mode in ('raw','center','sham')
 a=block(role);v=res[a];n=v.norm();u=unit(v)
 if mode=='raw':return res
 z=unit(u-mu)
 if mode=='sham':
  # Same change angle, fixed tangent without target or context assignment.
  k=torch.cos(torch.arange(24,dtype=u.dtype,device=u.device)*(2*math.pi*5/24))
  t=unit(k-torch.dot(k,u)*u);co=torch.clamp(torch.dot(u,z),-1.,1.)
  z=unit(co*u+torch.sqrt(torch.clamp(1-co*co,min=0))*t)
 out=res.clone();out[a]=z*n
 assert abs(float(out.norm()-res.norm()))<2e-6 and abs(float(out[a].norm()-n))<2e-6
 return out
