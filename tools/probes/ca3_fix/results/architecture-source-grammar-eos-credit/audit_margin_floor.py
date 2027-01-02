"""Detached active-set exact minimum norm certificate on actual TRAIN teacher features only."""
import gzip,json,itertools
from pathlib import Path
import numpy as np
p=Path(__file__).parent;out={}
for seed in (2333,2339):
 tag=f'{seed}-typed';n=list(map(json.loads,gzip.open(p/f'{tag}-results/{tag}-main.jsonl.gz','rt')))
 teachers=[z for z in n if z['stage']=='teacher'];assert {z['case']for z in teachers}=={z['key']for z in n[0]['cases']if z['split']=='train'} and all(z['exact_owner']for z in teachers)
 rr=[r for z in teachers for r in z['rows']];assert len(rr)==8 and all(r['eventful']and r['max_dot_error']<1e-5 for r in rr)
 cont=[r for r in rr if r['position']==0];stop=[r for r in rr if r['position']==1];C=np.array([r['feature']for r in cont]);S=np.array([r['feature']for r in stop])
 _,sv,V=np.linalg.svd(S,full_matrices=False);rank=int((sv>np.finfo(float).eps*max(S.shape)*sv[0]).sum());Q=V[:rank];CP=C-(C@Q.T)@Q;A=-CP;cap=next(z['cap']for z in n if z['stage']=='fit_gate')
 margins={}
 for margin in (0.,.15,.20):
  b=np.array([max(0.,r['obs_eos']-r['obs_target']+margin)for r in cont]);sol=[]
  for k in range(1,len(b)+1):
   for idx in itertools.combinations(range(len(b)),k):
    I=list(idx);B=A[I];lam=np.linalg.solve(B@B.T,b[I]);x=B.T@lam;slack=A@x-b
    if lam.min()>=-1e-9 and slack.min()>=-1e-9:
     dual=np.zeros(len(b));dual[I]=lam
     assert np.max(np.abs(x-A.T@dual))<1e-8 and np.max(np.abs(dual*slack))<1e-8 and np.max(np.abs(S@x))<1e-8
     sol.append({'active_set':I,'norm':float(np.linalg.norm(x)),'slack':slack.tolist(),'dual':dual.tolist(),'stationarity_max':float(np.abs(x-A.T@dual).max()),'complementarity_max':float(np.abs(dual*slack).max()),'stop_dot_max':float(np.abs(S@x).max())})
  assert sol;best=min(sol,key=lambda q:q['norm']);equality=np.linalg.pinv(A)@b
  margins[str(margin)]={'inequality_minimum':best,'equality_minimum':float(np.linalg.norm(equality)),'feasible_at_original_cap':best['norm']<=cap,'fraction_of_EOS_column_norm':best['norm']/(2*cap)}
 out[tag]={'actual_teacher_cases':[r['case']for r in cont],'STOP_rank':rank,'C_projected_singular_values':np.linalg.svd(CP,compute_uv=False).tolist(),'actual_cap':cap,'margin_floor':margins,'detached_train_only':True}
print(json.dumps(out,indent=2))
