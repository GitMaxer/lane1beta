"""A18 synthetic benchmark of bounded partial-label statistic updates, no native."""
import argparse,hashlib,json,resource,time
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
D=96;AX=6;OLD=8;NEW=9;SEEDS=(479,487);A=48000;B=32000;CAL=8000;TEST=12000

def world(seed):
 rng=np.random.default_rng(seed);freq=np.arange(1,OLD+1,dtype=float)**-1.2;freq/=freq.sum();codes=rng.normal(size=(AX,NEW,12));mix=rng.normal(size=(AX,12,D))/np.sqrt(12*AX);inter=rng.normal(size=(12,D))/np.sqrt(12);drift=rng.normal(size=D);drift/=np.sqrt(np.mean(drift*drift));
 def sample(n,new=False,held=False,shift=False,force_new=False):
  y=rng.choice(OLD,(n,AX),p=freq)
  if new:y[rng.random((n,AX))<.08]=OLD
  if force_new:y[np.arange(n),rng.integers(AX,size=n)]=OLD
  if held:y[:,0]=1;y[:,1]=2
  else:
   bad=(y[:,0]==1)&(y[:,1]==2)
   while bad.any():y[bad,1]=rng.choice(OLD,int(bad.sum()),p=freq);bad=(y[:,0]==1)&(y[:,1]==2)
  x=np.zeros((n,D))
  for j in range(AX):x+=codes[j,y[:,j]]@mix[j]
  x+=.24*(codes[0,y[:,0]]*codes[1,y[:,1]])@inter;x+=rng.normal(0,.70,size=x.shape)
  if shift:x+=.20*drift+.08*np.tanh(x)
  return x,y
 def partial(x,y,stage):
  # Explicit MNAR synthetic observation process; latent labels not carried into learner.
  p=.80-.045*np.minimum(y,7)-.20*(y==OLD)+.10*(x[:,:AX]>0)-.06*stage;p=np.clip(p,.12,.95);m=rng.random(y.shape)<p;obs=np.where(m,y,-1);return obs
 xa,ya=sample(A);xb,yb=sample(B,new=True,shift=True);ca,cy=sample(CAL//2,new=True,shift=True);cb,cz=sample(CAL//2,held=True);xv=np.r_[ca,cb];yv=np.r_[cy,cz];del ca,cb,cy,cz
 xt0,yt0=sample(4000);xt1,yt1=sample(2000,shift=True);xt2,yt2=sample(3000,held=True,shift=True);xt3,yt3=sample(3000,new=True,shift=True,force_new=True);xt=np.r_[xt0,xt1,xt2,xt3];yt=np.r_[yt0,yt1,yt2,yt3];del xt0,xt1,xt2,xt3,yt0,yt1,yt2,yt3
 oa=partial(xa,ya,0);ob=partial(xb,yb,1);mu=xa.mean(axis=0);std=xa.std(axis=0);std=np.maximum(std,1e-8)
 for x in (xa,xb,xv,xt):x-=mu;x/=std
 return xa,oa,xb,ob,xv,yv,xt,yt,dict(scaler_bytes=mu.nbytes+std.nbytes,initial_observed_per_axis=(oa>=0).sum(axis=0).tolist(),B_observed_per_axis=(ob>=0).sum(axis=0).tolist(),initial_rare_7_observed=(oa==7).sum(axis=0).tolist(),B_new_observed=(ob==OLD).sum(axis=0).tolist(),full_initial_rows=int(np.all(oa>=0,axis=1).sum()),full_B_rows=int(np.all(ob>=0,axis=1).sum()))

def augment(x):return np.column_stack((x,np.ones(len(x))))
def reg(n):a=np.ones(n);a[-1]=0;return a

def stats(x,y,k,kind='full'):
 a=augment(x);G=[];b=[]
 for j in range(AX):
  m=y[:,j]>=0;z=a[m];t=y[m,j];assert np.all(t<k);G.append(np.sum(z*z,axis=0)if kind=='diag'else z.T@z);b.append(z.T@np.eye(k)[t]);
 return G,b

def solve(G,b,kind='full'):
 return [b[j]/(G[j]+reg(len(G[j])))[:,None]if kind=='diag'else np.linalg.solve(G[j]+np.diag(reg(len(G[j]))),b[j])for j in range(AX)]

def probs(W,x):
 a=augment(x);return [softmax(a@w,axis=1)for w in W]

def product_id(Y):return np.asarray(Y)@np.power(NEW,np.arange(AX),dtype=np.int64)
def known_products(obs):return np.unique(product_id(obs[np.all(obs>=0,axis=1)]))

def compose(P):
 pred=np.column_stack([p.argmax(axis=1)for p in P]);conf=np.prod(np.column_stack([p[np.arange(len(p)),pred[:,j]]for j,p in enumerate(P)]),axis=1);return pred,product_id(pred),conf

def calibrate(P,y,known):
 pred,c,conf=compose(P);actual=product_id(y);kn=np.isin(actual,known);uk=~kn;eligible=np.isin(c,known)
 if not uk.any()or not kn.any():return np.inf,dict(assessed=False,known=int(kn.sum()),unknown=int(uk.sum()),val_fa=None)
 best=None
 for t in np.r_[-np.inf,np.unique(np.quantile(conf,np.linspace(0,1,101))),np.inf]:
  a=eligible&(conf>=t);fa=float(np.mean(a[uk]));correct=int(np.sum(a&kn&(c==actual)));key=(fa<=.15,correct if fa<=.15 else -fa,-fa,float(t))
  if best is None or key>best[0]:best=(key,float(t),fa)
 return best[1],dict(assessed=True,known=int(kn.sum()),unknown=int(uk.sum()),val_fa=best[2])

def evaluate(P,y,known,cut):
 pred,c,conf=compose(P);actual=product_id(y);kn=np.isin(actual,known);uk=~kn;accept=np.isin(c,known)&(conf>=cut);correct=pred==y;new=y==OLD;old=~new
 def mean(a,m):return float(np.mean(a[m]))if m.any()else None
 return dict(axis_accuracy=float(correct.mean()),axis_macro_f1=float(np.mean([f1_score(y[:,j],pred[:,j],labels=np.unique(y[:,j]),average='macro',zero_division=0)for j in range(AX)])),exact_product=float(np.mean(c==actual)),new_label_recall=mean(correct,new),old_label_accuracy=mean(correct,old),observed_child_count=int(kn.sum()),unknown_child_count=int(uk.sum()),unknown_child_false_accept=mean(accept,uk),unknown_exact_refused=mean((c==actual)&~accept,uk),known_child_exact_accepted=mean((c==actual)&accept,kn),known_child_accept=mean(accept,kn)),correct

class Ledger:
 """Finite B horizon. No historical A mutation, exact row/expected-value checks."""
 def __init__(self,x,uid0,labels,G,b):
  self.x=x.copy();self.x.flags.writeable=False;self.uid=np.arange(uid0,uid0+len(x),dtype=np.int64);self.uid0=uid0;self.labels=labels.copy();self.G=[z.copy()for z in G];self.b=[np.pad(z,((0,0),(0,1)))for z in b];self.admitted=False
 def append_batch(self,uids):
  if self.admitted or not np.array_equal(uids,self.uid)or len(np.unique(uids))!=len(uids):raise ValueError('duplicate/foreign batch')
  g,b=stats(self.x,self.labels,NEW)
  for j in range(AX):self.G[j]+=g[j];self.b[j]+=b[j]
  self.admitted=True
 def change(self,uid,axis,expected,row,new):
  if not self.admitted or type(uid) is not int or type(axis) is not int or type(expected) is not int or type(new) is not int or not 0<=axis<AX or not self.uid0<=uid<self.uid0+len(self.x):raise ValueError('foreign event')
  i=uid-self.uid0
  if expected<0 or int(self.labels[i,axis])!=expected or not -1<=new<NEW or new==expected or not isinstance(row,np.ndarray)or row.shape!=(D,)or row.dtype!=self.x.dtype or row.tobytes()!=self.x[i].tobytes():raise ValueError('stale/missing/changed event')
  a=np.r_[self.x[i],1.];self.b[axis][:,expected]-=a
  if new>=0:self.b[axis][:,new]+=a
  else:self.G[axis]-=np.outer(a,a)
  self.labels[i,axis]=new
 def bytes_horizon(self):return self.x.nbytes+self.uid.nbytes+self.labels.nbytes

def logistic(x,obs,k):
 models=[];size=0
 for j in range(AX):
  m=obs[:,j]>=0;assert len(np.unique(obs[m,j]))==k;model=LogisticRegression(C=1,class_weight='balanced',max_iter=100,solver='lbfgs');model.fit(x[m],obs[m,j]);size+=model.coef_.nbytes+model.intercept_.nbytes+model.classes_.nbytes;models.append(model)
 return models,size

def logistic_probs(models,x):return [m.predict_proba(x)for m in models]

def report_arm(before,after,cal0,cal1,yv,yt,known0,known1,payload0,payload1,stats0,stats1):
 cut0,m0=calibrate(cal0,yv,known0);cut1,m1=calibrate(cal1,yv,known1);regions=[('old_clean',slice(0,4000)),('old_shift',slice(4000,6000)),('heldout_combo',slice(6000,9000)),('new_label',slice(9000,12000))];out={}
 for name,sl in regions:
  old,co=evaluate([p[sl]for p in before],yt[sl],known0,cut0);new,cn=evaluate([p[sl]for p in after],yt[sl],known1,cut1);anchor=int(co.sum());out[name]=dict(before=old,after=new,old_anchor=anchor,retained=int(np.sum(co&cn)))
 return dict(regions=out,cal_before=m0,cal_after=m1,payload_before=int(payload0),payload_after=int(payload1),stats_before=int(stats0),stats_after=int(stats1))

def run(seed):
 start=time.perf_counter();xa,oa,xb,ob,xv,yv,xt,yt,prov=world(seed);rng=np.random.default_rng(seed+1000);wrong=ob.copy();events=[]
 for j in range(AX):
  ii=rng.permutation(np.flatnonzero(ob[:,j]>=0))[:256];assert len(ii)==256
  for i in ii[:128]:
   t=int(ob[i,j]);bad=(t+1)%NEW;wrong[i,j]=bad;events.append((int(i),j,bad,t))
  for i in ii[128:]:events.append((int(i),j,int(ob[i,j]),-1))
 t=time.perf_counter();G,b=stats(xa,oa,OLD);Wa=solve(G,b);initial=time.perf_counter()-t;t=time.perf_counter();L=Ledger(xb,A,wrong,G,b);L.append_batch(L.uid);negative=0
 try:L.append_batch(L.uid)
 except ValueError:negative+=1
 i,j,e,n=events[0];other=[(g.tobytes(),v.tobytes())for k,(g,v)in enumerate(zip(L.G,L.b))if k!=j];g_before=L.G[j].copy();L.change(A+i,j,e,xb[i],n);assert other==[(g.tobytes(),v.tobytes())for k,(g,v)in enumerate(zip(L.G,L.b))if k!=j];assert np.array_equal(L.G[j],g_before)
 for args in [(A+i,j,e,xb[i],n),(A-1,j,e,xb[i],n),(A+i,j,n,xb[i]+1,e)]:
  try:L.change(*args)
  except ValueError:negative+=1
 mi,mj=map(int,np.argwhere(L.labels<0)[0]);
 try:L.change(A+mi,mj,-1,xb[mi],0)
 except ValueError:negative+=1
 assert negative==5
 for i,j,e,n in events[1:]:L.change(A+i,j,e,xb[i],n)
 Wb=solve(L.G,L.b);local=time.perf_counter()-t;final=L.labels.copy();expected=ob.copy()
 for i,j,e,n in events:expected[i,j]=n
 assert np.array_equal(final,expected);assert all(w.shape[1]==OLD for w in Wa)and all(w.shape[1]==NEW for w in Wb);assert np.all((final==OLD).sum(axis=0)>0)
 t=time.perf_counter();both=np.r_[xa,xb];labels=np.r_[oa,final];RG,Rb=stats(both,labels,NEW);RW=solve(RG,Rb);replay=time.perf_counter()-t;wg=max(float(np.max(np.abs(a-b)))for a,b in zip(Wb,RW));gg=max(float(np.max(np.abs(a-b)))for a,b in zip(L.G,RG));bb=max(float(np.max(np.abs(a-b)))for a,b in zip(L.b,Rb));assert wg<1e-8 and gg<1e-5 and bb<1e-5
 kp0=known_products(oa);kp1=known_products(labels);base=prov['scaler_bytes'];arms={};times={};model_bytes=lambda W:sum(w.nbytes for w in W);stat_bytes=lambda G,b:sum(v.nbytes for v in G+b)
 t=time.perf_counter();arms['exact_ridge']=report_arm(probs(Wa,xt),probs(Wb,xt),probs(Wa,xv),probs(Wb,xv),yv,yt,kp0,kp1,base+model_bytes(Wa),base+model_bytes(Wb),stat_bytes(G,b),stat_bytes(L.G,L.b));times['exact_score_cal_report_s']=time.perf_counter()-t
 for mode in ('diag','lowrank'):
  t=time.perf_counter()
  if mode=='diag':aa,ab,av,at=xa,both,xv,xt;size=base;kind='diag'
  else:
   vals,U=np.linalg.eigh(xa.T@xa);U=U[:,-32:];aa,ab,av,at=[v@U for v in (xa,both,xv,xt)];size=base+U.nbytes;kind='full'
  da,db=stats(aa,oa,OLD,kind);dw=solve(da,db,kind);dg,dh=stats(ab,labels,NEW,kind);dz=solve(dg,dh,kind);times[mode+'_initial_and_final_fit_s']=time.perf_counter()-t;t=time.perf_counter();arms[mode]=report_arm(probs(dw,at),probs(dz,at),probs(dw,av),probs(dz,av),yv,yt,kp0,kp1,size+model_bytes(dw),size+model_bytes(dz),stat_bytes(da,db),stat_bytes(dg,dh));times[mode+'_score_cal_report_s']=time.perf_counter()-t
  del aa,ab,av,at,da,db,dw,dg,dh,dz
 t=time.perf_counter();ma,sa=logistic(xa,oa,OLD);times['logistic_A_fit_s']=time.perf_counter()-t;t=time.perf_counter();mb,sb=logistic(both,labels,NEW);times['logistic_full_refit_s']=time.perf_counter()-t;t=time.perf_counter();arms['logistic']=report_arm(logistic_probs(ma,xt),logistic_probs(mb,xt),logistic_probs(ma,xv),logistic_probs(mb,xv),yv,yt,kp0,kp1,base+sa,base+sb,0,0);times['logistic_score_cal_report_s']=time.perf_counter()-t
 return dict(seed=seed,source=prov,known_products_before=len(kp0),known_products_after=len(kp1),stable_old_ids=True,ledger_horizon_bytes=L.bytes_horizon(),ledger_negative_controls=negative,untouched_head_exact=True,correction_gram_exact=True,corrected_events=AX*128,retracted_events=AX*128,weight_replay_max_diff=wg,gram_replay_max_diff=gg,rhs_replay_max_diff=bb,initial_exact_fit_s=initial,local_B_and_revision_s=local,independent_full_refit_s=replay,times=times,models=arms,runtime_s=time.perf_counter()-start)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);a=ap.parse_args();start=time.perf_counter();rows=[]
 for seed in SEEDS:
  row=run(seed);rows.append(row);print(seed,{k:{r:round(v['after']['axis_accuracy'],4)for r,v in m['regions'].items()}for k,m in row['models'].items()},flush=True)
 a.output.write_text(json.dumps(dict(synthetic=True,source_count_per_seed=A+B+CAL+TEST,rows=rows,runtime_s=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
