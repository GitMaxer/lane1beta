import json,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from drift_isometry import norm,fit,mean_rotation

def feature(row):
 z=next((x for x in row['rows']if x['position']==0 and x.get('eventful')and 'feature'in x),None)
 if z is None:return None
 a=np.asarray(z['feature'],dtype=np.float32);assert data_sha256(torch.from_numpy(a))==z['feature_sha'];return norm(a)

def run(p):
 raw=p.read_bytes();r=json.loads(raw);assert r['status']=='complete';out=[]
 for arm,a in r['arms'].items():
  ev=a['evaluations'];pairs=[('A4','A6'),('A6','B1'),('A6','B3')]
  for early,late in pairs:
   if early not in ev or late not in ev:continue
   old={s:feature(ev[early][s])for s in r['A']+r['AH']};cur={s:feature(ev[late][s])for s in r['A']+r['AH']};train=[s for s in r['A']if old[s]is not None and cur[s]is not None];held=[s for s in r['AH']if old[s]is not None and cur[s]is not None]
   if len(train)<3 or not held:out.append(dict(arm=arm,early=early,late=late,status='missing_eventful_features',train=train,held=held));continue
   X=np.stack([cur[s]for s in train]);Y=np.stack([old[s]for s in train]);x=np.stack([cur[s]for s in held]);y=np.stack([old[s]for s in held]);B=[feature(ev[late][s])for s in r['BH']if s in ev[late]];B=[z for z in B if z is not None];bb=np.stack(B)if B else None;maps={'identity':lambda z:z,'mean':mean_rotation(X,Y),'orthogonal':fit(X,Y),'regularized':fit(X,Y,.25*len(X)),'sham':fit(X,np.roll(Y,1,axis=0))};res={}
   for k,m in maps.items():
    xx=m(X);hh=m(x);res[k]=dict(train_cos=np.sum(xx*Y,axis=1).tolist(),held_cos=np.sum(hh*y,axis=1).tolist(),held_correct_reference=int(sum((hh@y.T).argmax(axis=1)==np.arange(len(held)))),new_B_cos_to_current=[]if bb is None else np.sum(m(bb)*bb,axis=1).tolist(),train_gram_error=float(np.max(abs(xx@xx.T-X@X.T))),rank=getattr(m,'rank',0))
   loo=[]
   for i in range(len(X)):
    keep=np.arange(len(X))!=i;v=fit(X[keep],Y[keep])(X[i]);loo.append(dict(source=train[i],raw=float(X[i]@Y[i]),mapped=float(v@Y[i])))
   out.append(dict(status='complete',arm=arm,early=early,late=late,train=train,held=held,gram_mismatch=float(np.max(abs(X@X.T-Y@Y.T))),results=res,leave_one_train_out=loo))
 return dict(source=p.name,sha=hashlib.sha256(raw).hexdigest(),seed=r['seed'],rows=out)
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[run(Path(x))for x in sys.argv[2:]];p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
