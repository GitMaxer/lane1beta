import numpy as np
from scipy.optimize import minimize, LinearConstraint
def solve(rows,stops,caps,margin=.20):
 C=np.asarray([z['feature']for z in rows],dtype=float);S=np.asarray([z['feature']for z in stops],dtype=float).reshape(-1,C.shape[1]);caps=np.asarray(caps,dtype=float)
 _,ss,V=np.linalg.svd(S,full_matrices=False);rk=int((ss>max(S.shape)*np.finfo(float).eps*ss.max()).sum())if len(ss)else 0;Q=V[:rk];CP=C-(C@Q.T)@Q
 _,cs,U=np.linalg.svd(CP,full_matrices=False);rank=int((cs>max(CP.shape)*np.finfo(float).eps*cs.max()).sum());Z=U[:rank].T;F=C@Z
 ids=rows[0]['known_ids'];k=len(ids);assert len(caps)==k and all(z['known_ids']==ids for z in rows)
 A=[];b=[];meta=[]
 for i,z in enumerate(rows):
  y=ids.index(z['target']);scores=z['known_scores']
  for j in range(k):
   if j==y:continue
   a=np.zeros((k,rank));a[y]=F[i];a[j]=-F[i];A.append(a.ravel());b.append(margin+scores[j]-scores[y]);meta.append((z['case'],ids[j]))
  a=np.zeros((k,rank));a[y]=F[i];A.append(a.ravel());b.append(margin+z['max_other_score']-scores[y]);meta.append((z['case'],'other_max'))
 A=np.stack(A);b=np.array(b)
 def norms(x):return np.linalg.norm(x.reshape(k,rank),axis=1)
 def capfun(x):return caps**2-(x.reshape(k,rank)**2).sum(axis=1)
 def capjac(x):
  z=x.reshape(k,rank);J=np.zeros((k,k,rank));J[np.arange(k),np.arange(k)]=-2*z;return J.reshape(k,-1)
 lc=LinearConstraint(A,b,np.inf);fun=lambda x:.5*np.dot(x,x);jac=lambda x:x
 uncon=minimize(fun,np.zeros(k*rank),jac=jac,constraints=[lc],method='SLSQP',options={'ftol':1e-10,'maxiter':2000})
 con=minimize(fun,uncon.x,jac=jac,constraints=[lc,{'type':'ineq','fun':capfun,'jac':capjac}],method='SLSQP',options={'ftol':1e-10,'maxiter':2000})
 def record(r):
  x=r.x;D=Z@x.reshape(k,rank).T
  return {'status':bool(r.success),'message':str(r.message),'norms':norms(x).tolist(),'min_slack':float((A@x-b).min()),'stop_error':float(np.abs(S@D).max())if len(S)else 0.,'max_cap_ratio':float((norms(x)/caps).max()),'active_constraints':[meta[i]for i in np.flatnonzero(abs(A@x-b)<1e-6)],'minimum_actual_margin':float(min(rows[i//k]['known_scores'][ids.index(rows[i//k]['target'])]+(C@D)[i//k,ids.index(rows[i//k]['target'])]-(rows[i//k]['max_other_score'] if meta[i][1]=='other_max' else rows[i//k]['known_scores'][ids.index(meta[i][1])]+(C@D)[i//k,ids.index(meta[i][1])]) for i in range(len(meta))) if len(meta)==len(rows)*k else -1),'total_norm':float(np.linalg.norm(D))},D
 ur,_=record(uncon);cr,D=record(con);cr['qualified']=cr['min_slack']>=-1e-7 and cr['stop_error']<1e-6 and cr['max_cap_ratio']<=1.00000001
 return D,{'unconstrained':ur,'bounded':cr,'STOP_rank':rk,'train_rank':rank,'caps':caps.tolist(),'constraint_count':len(b)}
if __name__=='__main__':
 import sys,json
 from pathlib import Path
 n=list(map(json.loads,Path(sys.argv[1]).read_text().splitlines()));fr=[z['actual']for z in n if z['stage']=='free_train_read'];st=[r for z in n if z['stage']=='teacher'for r in z['rows']if r['position']==1];caps=next(z for z in n if z['stage']=='fit_gate')['variants']['augmented_joint']['cap']
 assert len(fr)==len(st)==8 and all(x['eventful']and x['max_dot_error']<1e-5 for x in fr+st)
 D,report=solve(fr,st,caps);print(json.dumps(report,indent=2))
