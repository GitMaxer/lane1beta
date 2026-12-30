"""Fixed TRAIN-only opposing-pair centering with antisymmetric actor updates."""
import numpy as np
from scipy.optimize import minimize,LinearConstraint,linprog
def basis(a):
 _,s,V=np.linalg.svd(a,full_matrices=False)
 rank=int((s>max(a.shape)*np.finfo(float).eps*s.max()).sum()) if len(s) and s.max()>0 else 0
 return V[:rank],rank
def margins(rows,D):
 C=np.asarray([z['feature'] for z in rows],dtype=float)
 out=C@D+np.asarray([z['known_scores'] for z in rows],dtype=float);ids=rows[0]['known_ids']
 return np.asarray([out[i,ids.index(z['target'])]-max(z['max_other_score'],max(out[i,j] for j in range(len(ids)) if j!=ids.index(z['target']))) for i,z in enumerate(rows)])
def centers(first,D,pairs):
 C=np.asarray([z['feature'] for z in first]);sc=C@D+np.asarray([z['known_scores'] for z in first]);diff=sc[:,1]-sc[:,0]
 return {k:float(diff[ix].mean()) for k,ix in pairs.items()}
def solve(first,stop,caps,pairs,margin=.10):
 C=np.array([v['feature'] for v in first]);S=np.array([v['feature'] for v in stop]);Q,stoprank=basis(S);R,rank=basis(C-(C@Q.T)@Q);Z=R.T;F=C@Z
 ids=first[0]['known_ids'];B=np.array([-1.,1.,0.]);caps=np.asarray(caps,float);cap=float(caps.min());A=[];b=[];E=[];v=[]
 assert ids[-1]==50256 and all(z['known_ids']==ids for z in first+stop)
 assert len(pairs)==4 and sorted(i for ix in pairs.values() for i in ix)==list(range(8))
 for i,z in enumerate(first):
  y=ids.index(z['target']);ss=z['known_scores']
  for j in [j for j in range(3) if j!=y]+['other']:
   coeff=B[y] if j=='other' else B[y]-B[j];A.append(coeff*F[i]);b.append(margin+(z['max_other_score'] if j=='other' else ss[j])-ss[y])
 for key,ix in pairs.items():
  assert len(ix)==2 and len({first[i]['target']for i in ix})==2
  E.append(2*F[ix].sum(axis=0));v.append(-sum(first[i]['known_scores'][1]-first[i]['known_scores'][0]for i in ix))
 A=np.array(A);b=np.array(b);E=np.array(E);v=np.array(v)
 lp=linprog(np.zeros(rank),A_ub=-A,b_ub=-b,A_eq=E,b_eq=v,bounds=[(None,None)]*rank,method='highs')
 report={'mode':'antisymmetric_centered_exact_STOP','rank':rank,'STOP_rank':stoprank,'cap':cap,'margin':margin,'linear_feasible':bool(lp.success),'LP_message':str(lp.message)}
 if not lp.success:return np.zeros((C.shape[1],3)),dict(report,qualified=False)
 fn=lambda x:.5*np.dot(x,x);jac=lambda x:x
 a=minimize(fn,lp.x,jac=jac,constraints=[LinearConstraint(A,b,np.inf),LinearConstraint(E,v,v)],method='SLSQP',options={'ftol':1e-11,'maxiter':1000})
 d=Z@a.x;D=np.stack([-d,d,np.zeros_like(d)],axis=1);fm=margins(first,D);sm=margins(stop,D);stoperr=float(np.abs(S@D).max());centererr=float(np.abs(E@a.x-v).max())
 report.update(success=bool(a.success),message=str(a.message),actor_norm=float(np.linalg.norm(d)),cap_ratio=float(np.linalg.norm(d)/cap),first_margins=fm.tolist(),STOP_margins=sm.tolist(),max_STOP_score_delta=stoperr,max_train_pair_center_error=centererr,qualified=bool(fm.min()>=margin-1e-7 and np.linalg.norm(d)<=cap+1e-7 and stoperr<1e-6 and centererr<1e-7))
 return D,report
