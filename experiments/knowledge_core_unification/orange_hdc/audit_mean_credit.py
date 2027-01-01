import json,sys,hashlib
from pathlib import Path
import numpy as np
from audit_drift_isometry import feature
from drift_isometry import norm

def run(p):
 raw=p.read_bytes();d=json.loads(raw);assert d['status']=='complete';rr=[]
 for arm,a in d['arms'].items():
  ev=a['evaluations']
  for phase in('A6','B1','B3'):
   if phase not in ev:continue
   old=[feature(ev[phase][s])for s in d['A']if s in ev[phase]];held=[feature(ev[phase][s])for s in d['AH']if s in ev[phase]];new=[feature(ev[phase][s])for s in d['B']if s in ev[phase]];old=[x for x in old if x is not None];held=[x for x in held if x is not None];new=[x for x in new if x is not None]
   if len(old)<3 or not held or not new:continue
   X=np.stack(old);H=np.stack(held);B=np.stack(new);u=norm(X.mean(0));res=X-(X@u)[:,None]*u;_,s,v=np.linalg.svd(res,full_matrices=False);rrank=int((s>s[0]*1e-10).sum());_,s2,v2=np.linalg.svd(X,full_matrices=False);rank=int((s2>s2[0]*1e-10).sum());R=v[:min(2,rrank)].T;M=np.column_stack([u,R]);Q=v2[:rank].T;assert np.max(abs(M.T@M-np.eye(M.shape[1])))<1e-9;rows=[]
   for b in B:
    directions={'raw':b,'mean':b-u*(u@b),'mean_resid2':b-M@(M.T@b),'full':b-Q@(Q.T@b)}
    for lam in(.05,.25):directions[f'ridge{lam}']=b-X.T@np.linalg.solve(X@X.T+lam*np.eye(len(X)),X@b)
    q={}
    for k,z in directions.items():
     n=float(np.linalg.norm(z))
     if n<1e-10:q[k]=dict(degenerate=True);continue
     z=z/n;support=float(b@z);t=float(np.max(abs(X@z)));h=float(np.max(abs(H@z)));q[k]=dict(new_support=support,old_train_max=t,old_held_max=h,train_ratio=t/max(abs(support),1e-30),held_ratio=h/max(abs(support),1e-30),degenerate=False)
    rows.append(q)
   rr.append(dict(arm=arm,phase=phase,old_train_count=len(old),old_held_count=len(held),new_train_count=len(new),full_rank=rank,centered_residual_rank=rrank,mean_residual_rms=float(np.sqrt(np.mean(np.sum(res*res,axis=1)))),rows=rows))
 return dict(source=p.name,source_sha=hashlib.sha256(raw).hexdigest(),seed=d['seed'],rows=rr)
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[run(Path(x))for x in sys.argv[2:]];p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
