"""Pure conditional pre-write selection; no source/owner authority or write path."""
import numpy as np
import torch
from recovery import floor_cap,margins
from direction import choose,intervals
from dual import solve
from tracker import tracked_errors
def req(v,m):
 if not v:raise ValueError(m)
def envelope(S,Q,y,e,g,z,wn):
 D=g*np.outer(Q@z.astype(np.float64),e.astype(np.float64));s=S+D
 err=tracked_errors(wn,z,e,g,Q);i=np.arange(len(y));gap=s[i,y,None]-s;rad=err[i,y,None]+err
 gap[i,y]=np.inf
 return gap.min(1),(gap-rad).min(1),(gap+rad).min(1)
def propose(S,Q,y,x,e,g,eligible,wn,f=.01,tol=3e-5):
 S=np.asarray(S,np.float64);Q=np.asarray(Q,np.float64);y=np.asarray(y,np.int64);x=np.asarray(x);e=np.asarray(e);eligible=np.asarray(eligible)
 req(x.dtype==e.dtype==np.float32 and x.shape==(Q.shape[1],)and e.shape==(S.shape[1],)and S.shape[0]==len(Q)==len(y)==len(eligible)and eligible.dtype==np.bool_ and np.isfinite(S).all()and np.isfinite(Q).all()and np.isfinite(x).all()and np.isfinite(e).all(),"finite acquired source scores/teacher")
 R=float(np.linalg.norm(x.astype(np.float64)));req(R>1e-8,"actual nonzero teacher")
 m=margins(S,y);floor=np.minimum(m,f);D=g*np.outer(Q@x.astype(np.float64),e.astype(np.float64))
 alpha=floor_cap(S,D,y,eligible,f);base=(torch.from_numpy(x)*alpha).numpy()
 bm,bl,bh=envelope(S,Q,y,e,g,base,wn)
 def safe(l):return bool(np.all(l[eligible]>=floor[eligible]-tol)and np.all(l[eligible]>0))
 req(safe(bl),"original scalar lacks pre-write numeric floor certificate")
 selected=base;best=bm;upper=bh;lower=bl;mode="scalar";record=[]
 bd=float(x.astype(np.float64)@base.astype(np.float64));bestdot=bd
 # Exact real-ball maximum x·z <= ||x||² is attained at x.
 # The original candidate policy allows +1e-7 norm slack; do not
 # trade bitwise original writer identity for a tiny rounding surplus.
 if alpha==1.0:
  return base,dict(mode="scalar",scalar_alpha=alpha,scalar_dot=bd,teacher_dot=bd,scalar_margin=bm.tolist(),candidate_margin=bm.tolist(),candidate_lower=bl.tolist(),scalar_upper=bh.tolist(),eligible=eligible.tolist(),candidate_receipts=[],dual_upper=bd,execution_permitted=False,full_native_radius_shortcut=True)
 def consider(name,q):
  nonlocal selected,best,upper,lower,mode,bestdot
  q=np.asarray(q,np.float32);v,l,h=envelope(S,Q,y,e,g,q,wn);dot=float(x.astype(np.float64)@q.astype(np.float64))
  valid=bool(np.linalg.norm(q.astype(np.float64))<=R+1e-7 and safe(l)and np.all(l>=bh-tol)and np.all(l>=upper-tol))
  accepted=bool(valid and dot>bestdot+1e-8)
  record.append(dict(candidate=name,valid=valid,accepted=accepted,teacher_dot=dot,relative_scalar_worst=float(np.min(l-bh)),relative_incumbent_worst=float(np.min(l-upper)),eligible_lower_slack=float(np.min(l[eligible]-floor[eligible]))if eligible.any()else None))
  if accepted:selected=q;best=v;lower=l;upper=h;mode=name;bestdot=dot
 conv,_,_=choose(x,Q,S,y,e.astype(np.float64),g,base,eligible,f=f,pareto=True)
 consider("pareto",conv)
 # Dual optimum for original scalar-based source margin face. Acceptance
 # remains against both actual selected incumbent envelope and scalar.
 fl=np.where(eligible,np.maximum(floor,bm-2e-7),bm-2e-7)
 lo,hi=intervals(S,y,e.astype(np.float64),g,fl,np.ones(len(y),bool))
 q,d=solve(x,Q,lo,hi,selected)
 if d["primal_valid"]:consider("dual",q)
 return selected,dict(mode=mode,scalar_alpha=alpha,scalar_dot=bd,teacher_dot=bestdot,scalar_margin=bm.tolist(),candidate_margin=best.tolist(),candidate_lower=lower.tolist(),scalar_upper=bh.tolist(),eligible=eligible.tolist(),candidate_receipts=record,dual_upper=d["dual_upper"],execution_permitted=False,full_native_radius_shortcut=False)
