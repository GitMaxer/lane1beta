"""TRAIN only physical actor contrast, no heldout labels, exact EOS freeze."""
import numpy as np
from scipy.optimize import minimize,LinearConstraint,linprog
def basis(a):
 _,s,V=np.linalg.svd(a,full_matrices=False)
 rank=int((s>max(a.shape)*np.finfo(float).eps*s.max()).sum())if len(s) and s.max()>0 else 0
 return V[:rank],rank
def margins(rows,D):
 C=np.asarray([z['feature'] for z in rows],dtype=float);out=C@D+np.asarray([z['known_scores'] for z in rows],dtype=float)
 ids=rows[0]['known_ids']
 return np.asarray([out[i,ids.index(z['target'])]-max(z['max_other_score'],max(out[i,j] for j in range(len(ids)) if j!=ids.index(z['target']))) for i,z in enumerate(rows)])
def solve(first,stop,caps,mode,margin=.10):
 C=np.asarray([z['feature'] for z in first]);S=np.asarray([z['feature'] for z in stop]);caps=np.asarray(caps,float)
 assert caps.shape==(2,) and np.all(caps>0)
 ids=first[0]['known_ids'];assert ids[-1]==50256 and all(z['known_ids']==ids for z in first+stop)
 anti=mode=='antisymmetric_exact_STOP';lock=mode!='actor_STOP_margin'
 B=np.array([[-1.],[1.],[0.]]) if anti else np.array([[1.,0.],[0.,1.],[0.,0.]])
 usecaps=np.array([caps.min()]) if anti else caps
 Q,stoprank=basis(S)
 U=(C-(C@Q.T)@Q) if lock else np.vstack([C,S])
 R,rank=basis(U);Z=R.T;k=B.shape[1];samples=first if lock else first+stop
 if rank==0:
  D=np.zeros((C.shape[1],3));return D,{'mode':mode,'qualified':False,'reason':'zero_train_span','STOP_rank':stoprank,'train_rank':rank}
 F=np.asarray([z['feature'] for z in samples])@Z;A=[];b=[];meta=[]
 for i,z in enumerate(samples):
  y=ids.index(z['target']);ss=z['known_scores']
  for j in [j for j in range(3) if j!=y]+['other']:
   coeff=B[y] if j=='other' else B[y]-B[j]
   A.append((coeff[:,None]*F[i]).ravel());b.append(margin+(z['max_other_score'] if j=='other' else ss[j])-ss[y]);meta.append([z['case'],j])
 A=np.asarray(A);b=np.asarray(b);lc=LinearConstraint(A,b,np.inf)
 fun=lambda x:.5*np.dot(x,x);jac=lambda x:x
 def capfun(x):return usecaps**2-(x.reshape(k,rank)**2).sum(axis=1)
 def capjac(x):
  z=x.reshape(k,rank);J=np.zeros((k,k,rank));J[np.arange(k),np.arange(k)]=-2*z;return J.reshape(k,-1)
 lp=linprog(np.zeros(k*rank),A_ub=-A,b_ub=-b,bounds=[(None,None)]*(k*rank),method='highs')
 def rec(opt):
  x=opt.x;D=Z@x.reshape(k,rank).T@B.T
  D[:,-1]=0.
  norm=np.linalg.norm(D[:,:2],axis=0);fm=margins(first,D);sm=margins(stop,D);stop_err=float(np.abs(S@D).max())
  finite=np.isfinite(D).all() and np.isfinite(fm).all() and np.isfinite(sm).all()
  qualified=finite and float(fm.min())>=margin-1e-7 and np.all(norm<=caps+1e-7) and (stop_err<1e-6 if lock else float(sm.min())>=margin-1e-7)
  return D,{'success':bool(opt.success),'message':str(opt.message),'minimum_slack':float((A@x-b).min()),'norms':norm.tolist(),'total_norm':float(np.linalg.norm(D)),'max_cap_ratio':float((norm/caps).max()),'first_margins':fm.tolist(),'STOP_margins':sm.tolist(),'STOP_score_delta_max':stop_err,'qualified':bool(qualified),'actor_common_delta_norm':float(np.linalg.norm(D[:,0]+D[:,1]))}
 if not lp.success:
  D=np.zeros((C.shape[1],3));return D,{'mode':mode,'qualified':False,'reason':'linear_train_constraints_infeasible','lp_status':int(lp.status),'lp_message':str(lp.message),'STOP_rank':stoprank,'train_rank':rank,'constraints':len(b),'caps':caps.tolist()}
 u=minimize(fun,np.zeros(k*rank),jac=jac,constraints=[lc],method='SLSQP',options={'ftol':1e-10,'maxiter':1000})
 if not np.isfinite(u.x).all():u=minimize(fun,lp.x,jac=jac,constraints=[lc],method='SLSQP',options={'ftol':1e-10,'maxiter':1000})
 _,ur=rec(u)
 init=u.x if np.isfinite(u.x).all() and np.linalg.norm(u.x)<1e4 else np.zeros(k*rank)
 v=minimize(fun,init,jac=jac,constraints=[lc,{'type':'ineq','fun':capfun,'jac':capjac}],method='SLSQP',options={'ftol':1e-10,'maxiter':1500})
 D,vr=rec(v)
 return D,{'mode':mode,'qualified':vr['qualified'],'unconstrained':ur,'bounded':vr,'STOP_rank':stoprank,'train_rank':rank,'constraints':len(b),'caps':caps.tolist()}
