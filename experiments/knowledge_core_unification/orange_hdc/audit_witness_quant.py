import sys,json,hashlib,math
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from drift_isometry import norm
from audit_state_residual import residual,transport,classify
from witness_quant import quant

def feature(row):
 z=next((x for x in row['rows']if x['position']==0 and x.get('eventful')and 'feature'in x),None)
 if z is None:return None
 a=np.asarray(z['feature'],dtype=np.float32);assert data_sha256(torch.from_numpy(a))==z['feature_sha'];return a

def run(p):
 raw=p.read_bytes();d=json.loads(raw);assert d['status']=='complete';out=[]
 for arm,a in d['arms'].items():
  ev=a['evaluations']
  for early,late in [('A4','A6'),('A6','B1'),('A6','B3')]:
   if early not in ev or late not in ev:continue
   old={s:feature(ev[early][s])for s in d['A']+d['AH']};cur={s:feature(ev[late][s])for s in d['A']+d['AH']};train=[s for s in d['A']if old[s]is not None and cur[s]is not None];held=[s for s in d['AH']if old[s]is not None and cur[s]is not None];ctx=[int(s.split('-')[1])for s in train];target=np.array([int(s.split('-')[1])for s in held]);
   if len(train)<3 or not held or set(ctx)!={0,1}:continue
   order=train+held;Y=np.stack([old[s]for s in order]);X=np.stack([cur[s]for s in order]);n=len(train);u=norm(norm(X[:n]).mean(0)).astype(np.float32);v=norm(norm(Y[:n]).mean(0)).astype(np.float32);ud=norm(u);vd=norm(v);_,P=residual(norm(Y),vd);_,R=residual(norm(X),ud);true_cross=classify(transport(R[n:],ud,vd),P[:n],ctx,target);rows=[]
   for bits in(2,4,8):
    for mode in('global','residual'):
     xq=[];yq=[];payload=0
     for x,y in zip(X,Y):
      q,k=quant(x,bits,u if mode=='residual'else None);z,j=quant(y,bits,v if mode=='residual'else None);xq.append(q);yq.append(z);payload+=k+j
     xq=np.stack(xq);yq=np.stack(yq);xx=norm(xq);yy=norm(yq);_,rx=residual(xx,ud);_,ry=residual(yy,vd);cross=classify(transport(rx[n:],ud,vd),ry[:n],ctx,target)if np.all(np.linalg.norm(rx,axis=1)>1e-10)and np.all(np.linalg.norm(ry,axis=1)>1e-10)else None;before=np.concatenate((X,Y));after=np.concatenate((xq,yq));rs=np.concatenate((R,P));rq=np.concatenate((rx,ry));mask=(np.linalg.norm(rq,axis=1)>1e-10);rc=np.sum(norm(rs[mask])*norm(rq[mask]),axis=1)if mask.any()else np.array([]);extra=2*u.nbytes if mode=='residual'else 0;rows.append(dict(bits=bits,mode=mode,bytes=payload+extra,per_row_bytes=payload//len(before),shared_bytes=extra,exact_bytes=before.nbytes,relative_l2=(np.linalg.norm((before-after).astype(np.float64),axis=1)/np.linalg.norm(before.astype(np.float64),axis=1)).tolist(),feature_cos=np.sum(norm(before)*norm(after),axis=1).tolist(),residual_cos=rc.tolist(),residual_zero=int((~mask).sum()),cross_context=cross))
   out.append(dict(arm=arm,early=early,late=late,train=train,held=held,true_cross=true_cross,rows=rows))
 return dict(source=p.name,sha=hashlib.sha256(raw).hexdigest(),seed=d['seed'],rows=out)
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[run(Path(x))for x in sys.argv[2:]];p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
