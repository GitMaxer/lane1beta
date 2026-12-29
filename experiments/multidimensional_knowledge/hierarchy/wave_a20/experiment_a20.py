"""A20 synthetic covariance falsification, no native or raw source."""
import argparse,hashlib,json,resource,sys,time
from pathlib import Path
import numpy as np
from scipy.special import softmax,logsumexp
p=Path(__file__).resolve().parents[1]/'wave_a19'/'experiment_a19.py';assert hashlib.sha256(p.read_bytes()).hexdigest()=='61ee052db5a1acd8553b092a4d4f1064aecaf5cc8e445ff13a83d8610f536e97';sys.path.insert(0,str(p.parent))
from experiment_a19 import lda_weights,anchor_store,replay_logistic,arm,size,statsize,stats,solve,Ledger,probs,known_products,logistic,logistic_probs,AX,D,A,B,CAL,TEST,OLD,NEW
SEEDS=(503,509)
def world(seed):
 rng=np.random.default_rng(seed);freq=np.arange(1,OLD+1,dtype=float)**-1.2;freq/=freq.sum();code=rng.normal(size=(AX,NEW,12));mode=rng.normal(size=code.shape);sc=np.exp(rng.uniform(-1.0,.8,size=code.shape));shiftcode=rng.normal(size=code.shape);mix=rng.normal(size=(AX,12,D))/np.sqrt(12*AX);inter=rng.normal(size=(12,D))/np.sqrt(12)
 def sample(n,new=False,held=False,shift=False,force_new=False):
  y=rng.choice(OLD,(n,AX),p=freq)
  if new:y[rng.random((n,AX))<.08]=OLD
  if force_new:y[np.arange(n),rng.integers(AX,size=n)]=OLD
  if held:y[:,0]=1;y[:,1]=2
  else:
   bad=(y[:,0]==1)&(y[:,1]==2)
   while bad.any():y[bad,1]=rng.choice(OLD,int(bad.sum()),p=freq);bad=(y[:,0]==1)&(y[:,1]==2)
  prevalence=.25+.5*(y%2);prevalence=1-prevalence if shift else prevalence;sign=np.where(rng.random((n,AX))<prevalence,1.,-1.);x=np.zeros((n,D))
  for j in range(AX):
   z=code[j,y[:,j]]+.9*sign[:,j,None]*mode[j,y[:,j]]+.55*sc[j,y[:,j]]*rng.normal(size=(n,12));
   if shift:z+=.65*shiftcode[j,y[:,j]]
   x+=z@mix[j]
  x+=.45*(code[0,y[:,0]]*code[1,y[:,1]])@inter+rng.normal(0,.65,size=x.shape);x=np.tanh(.65*x)+.2*x
  if shift:x[:,:16]+=.4*x[:,16:32]*sign[:,0,None]
  return x,y,sign
 def partial(x,y,s,stage):
  p=.8-.045*np.minimum(y,7)-.20*(y==OLD)+.10*(x[:,:AX]>0)-.12*(s<0)-.06*stage;return np.where(rng.random(y.shape)<np.clip(p,.12,.95),y,-1)
 xa,ya,sa=sample(A);xb,yb,sb=sample(B,new=True,shift=True);oa=partial(xa,ya,sa,0);ob=partial(xb,yb,sb,1)
 for j in range(AX):
  ix=rng.permutation(np.flatnonzero(ob[:,j]==OLD));assert len(ix)>=16;ob[ix[16:],j]=-1
 del ya,yb,sa,sb
 c1,y1,_=sample(CAL//2,new=True,shift=True);c2,y2,_=sample(CAL//2,held=True);xv=np.r_[c1,c2];yv=np.r_[y1,y2];del c1,c2,y1,y2
 parts=[sample(4000),sample(2000,shift=True),sample(3000,held=True,shift=True),sample(3000,new=True,shift=True,force_new=True)];xt=np.concatenate([q[0]for q in parts]);yt=np.concatenate([q[1]for q in parts]);del parts
 mu=xa.mean(0);sd=np.maximum(xa.std(0),1e-8)
 for x in (xa,xb,xv,xt):x-=mu;x/=sd
 return xa,oa,xb,ob,xv,yv,xt,yt,dict(scaler_bytes=mu.nbytes+sd.nbytes,A_observed=(oa>=0).sum(0).tolist(),B_observed=(ob>=0).sum(0).tolist(),new_support=(ob==OLD).sum(0).tolist())
def covariances(G,b,shrink):
 out=[]
 for g,v in zip(G,b):
  n=v[-1];mu=v[:-1]/n;cv=(g[:-1,:-1]-v[:-1]@mu.T)/n.sum();cv=(cv+cv.T)*.5;out.append((1-shrink)*cv+np.eye(D)*(shrink*np.trace(cv)/D+1e-8))
 return out
def lda_shrink(G,b,t):
 out=[]
 for cv,v in zip(covariances(G,b,t),b):
  mu=v[:-1]/v[-1];w=np.linalg.solve(cv,mu);out.append(np.vstack((w,-.5*np.sum(mu*w,0))))
 return out
def squares(x,o,k):
 return [np.stack([np.sum(x[o[:,j]==c]**2,axis=0)for c in range(k)],axis=1)for j in range(AX)]
def qda(G,b,sq):
 out=[]
 for g,v,s in zip(G,b,sq):
  n=v[-1];mu=v[:-1]/n;var=np.maximum(s/n-mu**2,0);pool=np.maximum((g.diagonal()[:-1]-np.sum(v[:-1]*mu,1))/n.sum(),0);weight=n/(n+128);var=np.maximum(var*weight+pool[:,None]*(1-weight),1e-8);out.append((mu,var))
 return out
def qprob(m,x):return [softmax(-.5*(x*x@(1/v)-2*x@(u/v)+np.sum(u*u/v+np.log(v),axis=0)),axis=1)for u,v in m]
def modes(x):
 if len(x)<2:return np.zeros(len(x),bool)
 y=x-x.mean(0);_,U=np.linalg.eigh(y.T@y);p=y@U[:,-1];return p>=np.median(p)
def mode_anchors(x,o,seed):
 rng=np.random.default_rng(seed);out=[]
 for j in range(AX):
  ids=[]
  for c in range(OLD):
   i=np.flatnonzero(o[:,j]==c);m=modes(x[i]);a=rng.permutation(i[m])[:64];b=rng.permutation(i[~m])[:64];v=np.r_[a,b];rem=np.setdiff1d(i,v);v=np.r_[v,rng.permutation(rem)[:128-len(v)]];ids.extend(v)
  ids=np.array(ids,int);z=x[ids].copy();y=o[ids,j].copy();assert np.array_equal(z,x[ids]);z.flags.writeable=False;y.flags.writeable=False;ids.flags.writeable=False;out.append((z,y,ids))
 return out
def mixture(G,b,anchors,x=None,o=None):
 out=[]
 for j,(cv,v)in enumerate(zip(covariances(G,b,.1),b)):
  aa,ay,_=anchors[j];xx=aa if x is None else np.r_[aa,x[o[:,j]>=0]];yy=ay if x is None else np.r_[ay,o[o[:,j]>=0,j]];cent=[]
  for c in range(v.shape[1]):
   z=xx[yy==c];assert len(z)>=4;m=modes(z);cent.extend([z[m].mean(0),z[~m].mean(0)])
  mu=np.stack(cent,axis=1);w=np.linalg.solve(cv,mu);out.append(np.vstack((w,-.5*np.sum(mu*w,0))))
 return out
def mixprob(M,x):
 a=np.column_stack((x,np.ones(len(x))));return [softmax(logsumexp((a@w).reshape(len(x),-1,2),axis=2),axis=1)for w in M]
def run(seed):
 xa,oa,xb,ob,xv,yv,xt,yt,prov=world(seed);rng=np.random.default_rng(seed+1000);wrong=ob.copy();events=[]
 for j in range(AX):
  ii=rng.permutation(np.flatnonzero((ob[:,j]>=0)&(ob[:,j]<OLD)))[:256]
  for i in ii[:128]:t=int(ob[i,j]);bad=(t+1)%NEW;wrong[i,j]=bad;events.append((int(i),j,bad,t))
  for i in ii[128:]:events.append((int(i),j,int(ob[i,j]),-1))
 times={};t=time.perf_counter();G,b=stats(xa,oa,OLD);sqA=squares(xa,oa,OLD);times['A_stats_s']=time.perf_counter()-t;t=time.perf_counter();L=Ledger(xb,A,wrong,G,b);L.append_batch(L.uid);neg=0
 try:L.append_batch(L.uid)
 except ValueError:neg+=1
 i,j,e,n=events[0];other=[(g.tobytes(),v.tobytes())for k,(g,v)in enumerate(zip(L.G,L.b))if k!=j];L.change(A+i,j,e,xb[i],n);assert other==[(g.tobytes(),v.tobytes())for k,(g,v)in enumerate(zip(L.G,L.b))if k!=j]
 for args in [(A+i,j,e,xb[i],n),(A-1,j,e,xb[i],n),(A+i,j,n,xb[i]+1,e)]:
  try:L.change(*args)
  except ValueError:neg+=1
 mi,mj=map(int,np.argwhere(L.labels<0)[0]);
 try:L.change(A+mi,mj,-1,xb[mi],0)
 except ValueError:neg+=1
 assert neg==5
 for i,j,e,n in events[1:]:L.change(A+i,j,e,xb[i],n)
 final=L.labels.copy();assert np.all((final==OLD).sum(0)==16);expected=ob.copy()
 for i,j,e,n in events:expected[i,j]=n
 assert np.array_equal(final,expected);times['local_B_s']=time.perf_counter()-t;kp0=known_products(oa);kp1=known_products(np.r_[oa,final]);base=prov['scaler_bytes'];arms={}
 def score(name,a,z,func,sz0,sz1,st0,st1):arms[name]=arm(func(a,xt),func(z,xt),func(a,xv),func(z,xv),yv,yt,kp0,kp1,base+sz0,base+sz1,st0,st1)
 for name,sh in [('lda',.1),('lda_shrink',.5)]:
  t=time.perf_counter();a=lda_shrink(G,b,sh);z=lda_shrink(L.G,L.b,sh);times[name+'_heads_s']=time.perf_counter()-t;score(name,a,z,probs,size(a),size(z),statsize(G,b),statsize(L.G,L.b))
 t=time.perf_counter();dg,db=stats(xa,oa,OLD,'diag');eg,eb=stats(xb,final,NEW,'diag');eg=[a+b for a,b in zip(dg,eg)];eb=[np.pad(a,((0,0),(0,1)))+b for a,b in zip(db,eb)];a=lda_weights(dg,db,diagonal=True);z=lda_weights(eg,eb,diagonal=True);times['diag_heads_s']=time.perf_counter()-t;score('diag_lda',a,z,probs,size(a),size(z),statsize(dg,db),statsize(eg,eb))
 t=time.perf_counter();sqB=squares(xb,final,NEW);sq=[np.pad(a,((0,0),(0,1)))+b for a,b in zip(sqA,sqB)];a=qda(G,b,sqA);z=qda(L.G,L.b,sq);times['qda_heads_s']=time.perf_counter()-t;qsize=lambda m:sum(u.nbytes+v.nbytes for u,v in m);score('class_qda_diag',a,z,qprob,qsize(a),qsize(z),statsize(G,b)+sum(a.nbytes for a in sqA),statsize(L.G,L.b)+sum(a.nbytes for a in sq))
 t=time.perf_counter();uniform=anchor_store(xa,oa,seed+2000);mode=mode_anchors(xa,oa,seed+2000);times['anchors_build_s']=time.perf_counter()-t;abytes=lambda m:sum(x.nbytes+y.nbytes+i.nbytes for x,y,i in m);assert abytes(uniform)==abytes(mode)
 t=time.perf_counter();a=mixture(G,b,mode);z=mixture(L.G,L.b,mode,xb,final);times['mixture_fit_s']=time.perf_counter()-t;score('mixture_proto',a,z,mixprob,size(a),size(z),statsize(G,b),statsize(L.G,L.b))
 t=time.perf_counter();ma,sa=logistic(xa,oa,OLD);times['log_A_s']=time.perf_counter()-t
 for name,anchors in [('uniform_anchor_logit',uniform),('mode_anchor_logit',mode)]:
  t=time.perf_counter();m,s=replay_logistic(xb,final,anchors);times[name+'_B_s']=time.perf_counter()-t;score(name,ma,m,logistic_probs,sa,s,0,0)
 t=time.perf_counter();both=np.r_[xa,xb];labels=np.r_[oa,final];RG,Rb=stats(both,labels,NEW);RS=squares(both,labels,NEW);times['independent_stats_replay_s']=time.perf_counter()-t;delta=max(float(np.max(np.abs(a-b)))for a,b in zip(lda_shrink(L.G,L.b,.1),lda_shrink(RG,Rb,.1)));sqdelta=max(float(np.max(np.abs(a-b)))for a,b in zip(sq,RS));assert delta<1e-8 and sqdelta<1e-5
 t=time.perf_counter();mb,sb=logistic(both,labels,NEW);times['full_logit_B_refit_s']=time.perf_counter()-t;score('full_logistic',ma,mb,logistic_probs,sa,sb,0,0)
 return dict(seed=seed,source=prov,known_products_before=len(kp0),known_products_after=len(kp1),ledger_horizon_bytes=L.bytes_horizon(),anchor_bytes=abytes(mode),negative_controls=neg,untouched_head_exact=True,corrected=AX*128,retracted=AX*128,LDA_weight_replay_delta=delta,class_square_replay_delta=sqdelta,times=times,models=arms)
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();t=time.perf_counter();rows=[]
 for s in SEEDS:
  r=run(s);rows.append(r);print(s,{k:(round(v['calibrated']['regions']['new_label']['after']['new_label_recall'],4),round(v['calibrated']['regions']['old_clean']['after']['axis_accuracy'],4))for k,v in r['models'].items()},flush=True)
 a.out.write_text(json.dumps(dict(synthetic=True,source_count_per_seed=A+B+CAL+TEST,rows=rows,runtime_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
