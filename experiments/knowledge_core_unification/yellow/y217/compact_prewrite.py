"""Pure conditional pre-write selection; no source/owner authority or write path."""
import numpy as np
import torch
from recovery import floor_cap,margins
from compact_direction import choose
from direction import intervals
from witness import build,prune
from numerical import upper_norm
from dual import solve
from tracker import tracked_errors
def req(v,m):
 if not v:raise ValueError(m)
def build_center(S,Q,y,e,g,w):
 rows=[];tmax=upper_norm(Q,axis=1)*w.radius+1e-10
 for i,j in enumerate(y):
  keep=np.arange(len(e))!=j;gap=S[i,j]-S[i,keep];s=g*(float(e[j])-e[keep].astype(np.float64));rows.append(prune(gap,s,tmax[i]))
 def value(z):
  t=Q@z.astype(np.float64)
  return np.array([r.value(t[i])for i,r in enumerate(rows)])
 return value
def propose(S,Q,y,x,e,g,eligible,wn,f=.01,tol=3e-5):
 S=np.asarray(S,np.float64);Q=np.asarray(Q,np.float64);y=np.asarray(y,np.int64);x=np.asarray(x);e=np.asarray(e);eligible=np.asarray(eligible)
 req(x.dtype==e.dtype==np.float32 and x.shape==(Q.shape[1],)and e.shape==(S.shape[1],)and S.shape[0]==len(Q)==len(y)==len(eligible)and eligible.dtype==np.bool_ and np.isfinite(S).all()and np.isfinite(Q).all()and np.isfinite(x).all()and np.isfinite(e).all(),"finite acquired source scores/teacher")
 R=float(np.linalg.norm(x.astype(np.float64)));req(R>1e-8,"actual nonzero teacher")
 m=margins(S,y);floor=np.minimum(m,f);D=g*np.outer(Q@x.astype(np.float64),e.astype(np.float64))
 alpha=floor_cap(S,D,y,eligible,f);base=(torch.from_numpy(x)*alpha).numpy()
 witness,_=build(S,Q,y,e,g,wn,x);center=build_center(S,Q,y,e,g,witness)
 bm=center(base);bl,bh=witness.evaluate(base)
 def safe(l):return bool(np.all(l[eligible]>=floor[eligible]-tol)and np.all(l[eligible]>0))
 req(safe(bl),"original scalar lacks pre-write numeric floor certificate")
 selected=base;best=bm;upper=bh;lower=bl;mode="scalar";record=[]
 bd=float(x.astype(np.float64)@base.astype(np.float64));bestdot=bd
 def consider(name,q):
  nonlocal selected,best,upper,lower,mode,bestdot
  q=np.asarray(q,np.float32);dot=float(x.astype(np.float64)@q.astype(np.float64))
  if np.linalg.norm(q.astype(np.float64))>R+1e-7:
   record.append(dict(candidate=name,valid=False,accepted=False,teacher_dot=dot,relative_scalar_worst=None,relative_incumbent_worst=None,eligible_lower_slack=None));return
  v=center(q);l,h=witness.evaluate(q)
  valid=bool(np.linalg.norm(q.astype(np.float64))<=R+1e-7 and safe(l)and np.all(l>=bh-tol)and np.all(l>=upper-tol))
  accepted=bool(valid and dot>bestdot+1e-8)
  record.append(dict(candidate=name,valid=valid,accepted=accepted,teacher_dot=dot,relative_scalar_worst=float(np.min(l-bh)),relative_incumbent_worst=float(np.min(l-upper)),eligible_lower_slack=float(np.min(l[eligible]-floor[eligible]))if eligible.any()else None))
  if accepted:selected=q;best=v;lower=l;upper=h;mode=name;bestdot=dot
 conv,_,_=choose(x,Q,S,y,e.astype(np.float64),g,base,eligible,f=f,pareto=True,evaluate=center)
 consider("pareto",conv)
 # Dual optimum for original scalar-based source margin face. Acceptance
 # remains against both actual selected incumbent envelope and scalar.
 fl=np.where(eligible,np.maximum(floor,bm-2e-7),bm-2e-7)
 lo,hi=intervals(S,y,e.astype(np.float64),g,fl,np.ones(len(y),bool))
 q,d=solve(x,Q,lo,hi,selected)
 if d["primal_valid"]:consider("dual",q)
 return selected,dict(mode=mode,scalar_alpha=alpha,scalar_dot=bd,teacher_dot=bestdot,scalar_margin=bm.tolist(),candidate_margin=best.tolist(),candidate_lower=lower.tolist(),scalar_upper=bh.tolist(),eligible=eligible.tolist(),candidate_receipts=record,dual_upper=d["dual_upper"],execution_permitted=False)
