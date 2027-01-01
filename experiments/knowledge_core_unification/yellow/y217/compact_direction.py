import numpy as np
from direction import req,margins,intervals,project
def choose(x,Q,S,y,e,g,base,eligible,f=.01,pareto=False,*,evaluate):
 x=np.asarray(x,np.float32);base=np.asarray(base,np.float32);Q=np.asarray(Q,np.float64);S=np.asarray(S,np.float64)
 req(x.shape==base.shape==(Q.shape[1],)and np.isfinite(x).all()and np.isfinite(base).all(),"actual finite represented directions")
 xd=x.astype(np.float64);bd=base.astype(np.float64);R=float(np.linalg.norm(xd));m=margins(S,y)
 def value(z):return evaluate(z)
 bm=value(base);floor=np.minimum(m,f);mask=eligible.copy()
 if pareto:
  # Unlike origin-feasible projection, the represented scalar is the
  # incumbent. Do not permit degradation even for negative source rows.
  floor=np.where(eligible,np.maximum(floor,bm-2e-7),bm-2e-7);mask=np.ones(len(y),bool)
 req(np.all(bm[eligible]>=np.minimum(m,f)[eligible]-3e-7)and np.all(bm[eligible]>0),"represented incumbent recovery")
 lo,hi=intervals(S,y,e,g,floor,mask)
 best=base.copy();bestdot=float(xd@bd);bestm=bm.copy();receipts=[]
 for scale in (1.,2.,4.,8.,16.):
  z,n=project(scale*xd,Q,lo,hi,R);q=z.astype(np.float32);norm=float(np.linalg.norm(q.astype(np.float64)));dot=float(xd@q.astype(np.float64));v=value(q) if norm<=R+1e-7 else np.full(len(y),-np.inf)
  valid=bool(norm<=R+1e-7 and np.all(v[eligible]>=np.minimum(m,f)[eligible]-3e-7)and np.all(v[eligible]>0)and (not pareto or np.all(v>=bm-5e-7)))
  receipts.append(dict(scale=scale,sweeps=n,valid=valid,dot=dot,norm=norm))
  if valid and dot>bestdot+1e-10:best=q;bestdot=dot;bestm=v
 return best,bestm,dict(teacher_dot=bestdot,scalar_dot=float(xd@bd),native_dot=float(xd@xd),norm=float(np.linalg.norm(best.astype(np.float64))),valid_search=receipts,noneligible_scalar_regressions=int(np.sum((bestm<bm-5e-7)&~eligible)),all_scalar_regressions=int(np.sum(bestm<bm-5e-7)),execution_permitted=False)
