"""Finite source-only direction search with explicit represented feasibility."""
import numpy as np
def req(v,m):
 if not v:raise ValueError(m)
def margins(S,y):
 a=S.copy();v=a[np.arange(len(y)),y].copy();a[np.arange(len(y)),y]=-np.inf;return v-a.max(1)
def intervals(S,y,e,g,floor,mask):
 S=np.asarray(S,np.float64);y=np.asarray(y,dtype=np.int64);e=np.asarray(e,np.float64);floor=np.asarray(floor,np.float64);mask=np.asarray(mask)
 req(S.ndim==2 and len(S)<=128 and S.shape[1]<=65536 and y.shape==(len(S),)and floor.shape==y.shape and mask.dtype==np.bool_ and mask.shape==y.shape and e.shape==(S.shape[1],)and np.isfinite(S).all()and np.isfinite(e).all()and np.isfinite(floor).all()and np.isfinite(g)and g>0 and np.all((0<=y)&(y<S.shape[1])),"finite bounded source constraints")
 lo=np.full(len(y),-np.inf);hi=np.full(len(y),np.inf)
 for i in np.flatnonzero(mask):
  t=y[i];c=g*(e[t]-e);slack=floor[i]-(S[i,t]-S[i]);r=np.arange(len(c))!=t
  pos=r&(c>0);neg=r&(c<0);zero=r&(c==0)
  req(np.all(slack[zero]<=1e-10),"infeasible constant rival")
  if pos.any():lo[i]=float(np.max(slack[pos]/c[pos]))
  if neg.any():hi[i]=float(np.min(slack[neg]/c[neg]))
  req(lo[i]<=hi[i]+1e-10,"empty source slab")
 return lo,hi
def project(sx,Q,lo,hi,R,*,sweeps=128):
 Q=np.asarray(Q,np.float64);x=np.asarray(sx,np.float64)
 n=np.linalg.norm(Q,axis=1);keep=(n>1e-14)&(np.isfinite(lo)|np.isfinite(hi))
 req(np.all(lo[~keep]<=1e-10)and np.all(hi[~keep]>=-1e-10),"zero source feature feasible")
 A=Q[keep]/n[keep,None];l=lo[keep]/n[keep];h=hi[keep]/n[keep]
 z=x.copy();p=np.zeros(len(A));b=np.zeros_like(z)
 for i in range(sweeps):
  old=z.copy()
  for j,q in enumerate(A):
   u=z+p[j]*q;v=float(q@u);w=float(np.clip(v,l[j],h[j]));z=u+(w-v)*q;p[j]=v-w
  u=z+b;norm=np.linalg.norm(u);z=u if norm<=R else u*(R/norm);b=u-z
  if np.linalg.norm(z-old)<1e-10:break
 return z,i+1
def choose(x,Q,S,y,e,g,base,eligible,f=.01,pareto=False):
 x=np.asarray(x,np.float32);base=np.asarray(base,np.float32);Q=np.asarray(Q,np.float64);S=np.asarray(S,np.float64)
 req(x.shape==base.shape==(Q.shape[1],)and np.isfinite(x).all()and np.isfinite(base).all(),"actual finite represented directions")
 xd=x.astype(np.float64);bd=base.astype(np.float64);R=float(np.linalg.norm(xd));m=margins(S,y)
 def value(z):return margins(S+g*np.outer(Q@z.astype(np.float64),e),y)
 bm=value(base);floor=np.minimum(m,f);mask=eligible.copy()
 if pareto:
  # Unlike origin-feasible projection, the represented scalar is the
  # incumbent. Do not permit degradation even for negative source rows.
  floor=np.where(eligible,np.maximum(floor,bm-2e-7),bm-2e-7);mask=np.ones(len(y),bool)
 req(np.all(bm[eligible]>=np.minimum(m,f)[eligible]-3e-7)and np.all(bm[eligible]>0),"represented incumbent recovery")
 lo,hi=intervals(S,y,e,g,floor,mask)
 best=base.copy();bestdot=float(xd@bd);bestm=bm.copy();receipts=[]
 for scale in (1.,2.,4.,8.,16.):
  z,n=project(scale*xd,Q,lo,hi,R);q=z.astype(np.float32);v=value(q);norm=float(np.linalg.norm(q.astype(np.float64)));dot=float(xd@q.astype(np.float64))
  valid=bool(norm<=R+1e-7 and np.all(v[eligible]>=np.minimum(m,f)[eligible]-3e-7)and np.all(v[eligible]>0)and (not pareto or np.all(v>=bm-5e-7)))
  receipts.append(dict(scale=scale,sweeps=n,valid=valid,dot=dot,norm=norm))
  if valid and dot>bestdot+1e-10:best=q;bestdot=dot;bestm=v
 return best,bestm,dict(teacher_dot=bestdot,scalar_dot=float(xd@bd),native_dot=float(xd@xd),norm=float(np.linalg.norm(best.astype(np.float64))),valid_search=receipts,noneligible_scalar_regressions=int(np.sum((bestm<bm-5e-7)&~eligible)),all_scalar_regressions=int(np.sum(bestm<bm-5e-7)),execution_permitted=False)
