"""Bounded source-only context conditioning; no output/teacher information."""
import torch
def unit(x):
 n=x.norm()
 if float(n)<=1e-6:raise ValueError('degenerate source context')
 return x/n
def conditioner(U,ridge=.1):
 assert U.shape==(24,3)and U.dtype==torch.float32 and ridge>0.
 assert torch.isfinite(U).all()and torch.allclose(U.norm(dim=0),torch.ones(3),atol=2e-6,rtol=0.)
 l,s,_=torch.linalg.svd(U.double(),full_matrices=False)
 w=torch.sqrt(ridge/(s*s+ridge))
 T=(torch.eye(24,dtype=torch.float64)+ (l*(w-1.))@l.T).to(U)
 assert float(torch.linalg.eigvalsh(T.double()).min())>0.
 return T
def transform(res,role,mu,T,mode):
 assert res.shape==(64,)and role in ('giver','receiver')and mode in ('raw','center','half','ridge')
 a=slice(24,48)if role=='giver'else slice(0,24);v=res[a]
 if mode=='raw':return res
 u=unit(v)
 z=unit(u-mu)if mode=='center'else unit(u-.5*mu)if mode=='half'else unit(T@u)
 out=res.clone();out[a]=z*v.norm()
 assert abs(float(out.norm()-res.norm()))<2e-6
 return out
