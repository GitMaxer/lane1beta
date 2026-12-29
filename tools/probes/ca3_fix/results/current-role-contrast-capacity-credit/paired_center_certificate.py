"""Exploratory TRAIN-only feasibility certificate for zero-centered opposing pairs.
No heldout access or fit; no native W installation. Fixed .10 margin, existing caps, exact STOP and EOS lock."""
import json,sys,numpy as np
from scipy.optimize import minimize,LinearConstraint,linprog
from collections import defaultdict
from solver import basis,margins
r=list(map(json.loads,open(sys.argv[1])));g=next(z for z in r if z['stage']=='fit_gate')
cases={v['key']:v for v in r[0]['cases'] if v['split']=='train'}
first=g['actual_train_first'];stop=g['actual_train_STOP']
assert len(first)==len(stop)==len(cases)==8 and all(x['case'] in cases and x['eventful'] and x['dot_error']<1e-5 for x in first+stop)
assert all(x['winner']==50256 for x in stop)
C=np.array([v['feature'] for v in first]);S=np.array([v['feature'] for v in stop]);Q,stoprank=basis(S);R,rank=basis(C-(C@Q.T)@Q);Z=R.T;F=C@Z
ids=first[0]['known_ids'];B=np.array([-1.,1.,0.]);caps=np.array(g['reports'][0]['caps']);cap=float(caps.min());A=[];b=[];groups=defaultdict(list)
for i,z in enumerate(first):
 y=ids.index(z['target']);ss=z['known_scores'];groups[cases[z['case']]['pair']].append(i)
 for j in [j for j in range(3) if j!=y]+['other']:
  coeff=B[y] if j=='other' else B[y]-B[j];A.append(coeff*F[i]);b.append(.10+(z['max_other_score'] if j=='other' else ss[j])-ss[y])
E=[];v=[]
for key,ix in groups.items():
 assert len(ix)==2 and len({first[i]['target']for i in ix})==2
 E.append(2*F[ix].sum(axis=0));v.append(-sum(first[i]['known_scores'][1]-first[i]['known_scores'][0]for i in ix))
A=np.array(A);b=np.array(b);E=np.array(E);v=np.array(v)
lp=linprog(np.zeros(rank),A_ub=-A,b_ub=-b,A_eq=E,b_eq=v,bounds=[(None,None)]*rank,method='highs')
out={'scope':'post-hoc train-only feasibility; no heldout access/no new native ticks','rank':rank,'STOP_rank':stoprank,'cap':cap,'margin':.10,'linear_feasible':bool(lp.success),'LP_message':str(lp.message)}
if lp.success:
 fn=lambda x:.5*np.dot(x,x);jac=lambda x:x
 a=minimize(fn,lp.x,jac=jac,constraints=[LinearConstraint(A,b,np.inf),LinearConstraint(E,v,v)],method='SLSQP',options={'ftol':1e-11,'maxiter':1000})
 d=Z@a.x;D=np.stack([-d,d,np.zeros_like(d)],axis=1)
 firstm=margins(first,D);stopm=margins(stop,D);stoperr=float(np.abs(S@D).max());centererr=float(np.abs(E@a.x-v).max())
 out.update(success=bool(a.success),message=str(a.message),actor_norm=float(np.linalg.norm(d)),cap_ratio=float(np.linalg.norm(d)/cap),first_margins=firstm.tolist(),STOP_margins=stopm.tolist(),max_STOP_score_delta=stoperr,max_train_pair_center_error=centererr,qualified=bool(firstm.min()>=.10-1e-7 and np.linalg.norm(d)<=cap+1e-7 and stoperr<1e-6 and centererr<1e-7))
print(json.dumps(out,indent=2,allow_nan=False))
