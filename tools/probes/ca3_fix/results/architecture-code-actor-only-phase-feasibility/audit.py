import json,gzip,sys,numpy as np
from scipy.optimize import minimize,LinearConstraint
from pathlib import Path
p=Path(sys.argv[1]);r=list(map(json.loads,gzip.open(p,'rt')));fr=[z for z in r if z['stage']=='train_free_read'];st=[z['rows'][0]for z in r if z['stage']=='teacher_stop'];assert len(fr)==len(st)==4 and all(z['eventful']and z['dot_error']<1e-5 for z in fr+st)
g=next(z for z in r if z['stage']=='fit_gate');assert g['qualified'] and g['teacher_STOP_correct']==3
rows=fr+st;ids=rows[0]['known_ids'];assert ids[-1]==50256 and all(z['known_ids']==ids for z in rows);caps=np.asarray(g['margin_gate']['caps'][:-1]);C=np.asarray([z['feature'] for z in rows]);_,s,V=np.linalg.svd(C,full_matrices=False);rk=int((s>max(C.shape)*np.finfo(float).eps*s.max()).sum());Z=V[:rk].T;F=C@Z;A=[];b=[];meta=[]
for i,z in enumerate(rows):
 y=ids.index(z['target']);sc=z['known_scores']
 for j in [j for j in range(len(ids))if j!=y]+['other_max']:
  a=np.zeros((len(caps),rk));
  if y<len(caps):a[y]+=F[i]
  if j!='other_max'and j<len(caps):a[j]-=F[i]
  A.append(a.ravel());b.append(.10+(z['max_other_score']if j=='other_max'else sc[j])-sc[y]);meta.append((z['case'],j))
A=np.stack(A);b=np.asarray(b);lc=LinearConstraint(A,b,np.inf);fun=lambda x:.5*np.dot(x,x);jac=lambda x:x
def cap(x):return caps**2-(x.reshape(len(caps),rk)**2).sum(axis=1)
def capjac(x):
 z=x.reshape(len(caps),rk);J=np.zeros((len(caps),len(caps),rk));J[np.arange(len(caps)),np.arange(len(caps))]=-2*z;return J.reshape(len(caps),-1)
u=minimize(fun,np.zeros(len(caps)*rk),jac=jac,constraints=[lc],method='SLSQP',options={'ftol':1e-11,'maxiter':2000});v=minimize(fun,u.x,jac=jac,constraints=[lc,{'type':'ineq','fun':cap,'jac':capjac}],method='SLSQP',options={'ftol':1e-11,'maxiter':2000})
def rec(o):
 D=Z@o.x.reshape(len(caps),rk).T;D=np.column_stack([D,np.zeros(C.shape[1])]);assert np.count_nonzero(D[:,-1])==0;norm=np.linalg.norm(D,axis=0);score=C@D+np.asarray([z['known_scores']for z in rows]);m=[]
 for i,z in enumerate(rows):
  k=ids.index(z['target']);m.append(float(score[i,k])-max(z['max_other_score'],max(float(score[i,j])for j in range(len(ids))if j!=k)))
 return {'success':bool(o.success),'message':str(o.message),'minimum_slack':float((A@o.x-b).min()),'norms':norm.tolist(),'total_norm':float(np.linalg.norm(D)),'max_cap_ratio':float((norm[:-1]/caps).max()),'EOS_delta_exact_zero':True,'first_margins':m[:4],'STOP_margins':m[4:],'qualified':bool(min(m)>=.10-1e-7 and np.all(norm[:-1]<=caps+1e-7) and np.count_nonzero(D[:,-1])==0)}
print(json.dumps({'scope':'detached train-only actual observed feature rows; no heldout fit or new physical trials','source':str(p.name),'original_three_column_norm':g['margin_gate']['bounded']['total_norm'],'train_rank':rk,'caps':caps.tolist(),'constraint_count':len(b),'unconstrained':rec(u),'bounded':rec(v)},indent=2))
