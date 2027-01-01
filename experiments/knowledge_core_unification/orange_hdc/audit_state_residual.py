import sys,json,hashlib
from pathlib import Path
import numpy as np
from audit_drift_isometry import feature
from drift_isometry import norm

def residual(x,u):
 a=x@u;r=x-a[...,None]*u;return a,r

def transport(r,src,dst):
 den=1.+float(src@dst);assert den>1e-4;z=r-(r@dst)[...,None]/den*(src+dst);np.testing.assert_allclose(np.linalg.norm(z,axis=-1),np.linalg.norm(r,axis=-1),atol=1e-12);return z

def classify(x,old,ctx,target):
 centers=np.stack([norm(old[np.array(ctx)==i].mean(0))for i in(0,1)]);s=norm(x)@centers.T;return dict(pred=s.argmax(axis=1).tolist(),margin=(s[np.arange(len(s)),target]-s[np.arange(len(s)),1-target]).tolist(),correct=int(sum(s.argmax(axis=1)==target)))

def run(p):
 raw=p.read_bytes();d=json.loads(raw);assert d['status']=='complete';out=[]
 for arm,a in d['arms'].items():
  ev=a['evaluations']
  for early,late in [('A4','A6'),('A6','B1'),('A6','B3')]:
   if early not in ev or late not in ev:continue
   old={s:feature(ev[early][s])for s in d['A']+d['AH']};cur={s:feature(ev[late][s])for s in d['A']+d['AH']};train=[s for s in d['A']if old[s]is not None and cur[s]is not None];held=[s for s in d['AH']if old[s]is not None and cur[s]is not None];ctx=[int(s.split('-')[1])for s in train];target=np.array([int(s.split('-')[1])for s in held]);
   if len(train)<3 or not held or set(ctx)!={0,1}:out.append(dict(status='missing',arm=arm,early=early,late=late));continue
   X=np.stack([cur[s]for s in train]);Y=np.stack([old[s]for s in train]);x=np.stack([cur[s]for s in held]);y=np.stack([old[s]for s in held]);u=norm(X.mean(0));v=norm(Y.mean(0));ax,rx=residual(x,u);ay,ry=residual(y,v);_,R=residual(X,u);_,P=residual(Y,v);t=transport(rx,u,v);reg=norm(t);oldres=norm(ry);heldcos=np.sum(reg*oldres,axis=1);B=[feature(ev[late][s])for s in d['BH']if s in ev[late]];B=[z for z in B if z is not None];
   res=dict(status='complete',arm=arm,early=early,late=late,train=train,held=held,state_cos=float(u@v),raw_held_cos=np.sum(x*y,axis=1).tolist(),residual_cos=heldcos.tolist(),current_amplitude=ax.tolist(),old_amplitude=ay.tolist(),current_residual_norm=np.linalg.norm(rx,axis=1).tolist(),old_residual_norm=np.linalg.norm(ry,axis=1).tolist(),within_current_raw=classify(x,X,ctx,target),within_current_residual=classify(rx,R,ctx,target),cross_raw=classify(x,Y,ctx,target),cross_residual=classify(t,P,ctx,target),cross_residual_sham=classify(t,P,[1-c for c in ctx],target),new_B_residual_norm=[])
   if B:
    bb=np.stack(B);aa,rr=residual(bb,u);res['new_B_residual_norm']=np.linalg.norm(rr,axis=1).tolist();res['new_B_amplitude']=aa.tolist()
   out.append(res)
 return dict(source=p.name,sha=hashlib.sha256(raw).hexdigest(),seed=d['seed'],rows=out)
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[run(Path(x))for x in sys.argv[2:]];p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
