"""Bounded source-only grouped minimax drift, experimental detached LP."""
import numpy as np
from scipy.optimize import linprog
def req(v,m):
 if not v:raise ValueError(m)
def solve(g,S,norms):
 g=np.asarray(g,np.float64);S=np.asarray(S,np.float64);norms=np.asarray(norms,np.float64)
 req(g.ndim==1 and 1<=len(g)<=65536 and S.shape==(len(g),4)and norms.shape==(4,)and np.isfinite(g).all()and np.isfinite(S).all()and np.isfinite(norms).all()and np.all(norms>=0),"bounded finite source rivals and block norms")
 A=np.column_stack((-S,np.ones(len(g))));c=[0.,0.,0.,0.,-1.]
 p=linprog(c,A_ub=A,b_ub=g,bounds=[(0.,1.)]*4+[(None,None)],method="highs")
 req(p.success,"complete bounded source LP")
 a=p.x[:4];value=float(np.min(g+S@a));lam=-np.asarray(p.ineqlin.marginals)
 req(np.min(lam)>=-1e-9 and abs(lam.sum()-1.)<1e-7,"nonnegative normalized dual")
 lam=np.maximum(lam,0);lam/=lam.sum()
 ub=float(lam@g+np.maximum(lam@S,0.).sum())
 req(ub>=value-1e-8 and ub-value<=1e-7 and np.all(a>=-1e-9)and np.all(a<=1+1e-9),"independent full-rival optimum certificate")
 tol=1e-6
 # Minimize a deterministic, source-only weighted L1 dose inside the
 # near-optimal face; the final primal margin is independently checked.
 q=linprog(norms,A_ub=-S,b_ub=g-(value-tol),bounds=[(0.,1.)]*4,method="highs")
 req(q.success,"near-optimal dose face")
 a=np.clip(q.x,0.,1.);new=float(np.min(g+S@a))
 req(new>=value-tol-1e-8 and new<=ub+1e-8,"valid full-rival selected source margin")
 return a,new,value,ub
