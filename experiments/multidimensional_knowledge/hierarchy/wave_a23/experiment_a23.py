"""A23 synthetic dependency learning from observed pairs only, no native."""
import argparse,json,resource,time
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata
K=(5,7,5,7,5,7);OLD=(4,6,4,6,4,6);D=72;A=28000;B=20000;SEEDS=(541,547);POL=('random','entropy','dependency')
def world(seed):
 r=np.random.default_rng(seed);code=r.normal(size=(6,7,10));mix=r.normal(size=(6,10,D))/np.sqrt(60);contextvec=r.normal(size=(3,D))*.12;drift=r.normal(size=(6,7,D))*.12
 def sample(n,new=False,shift=False,held=False,force_new=False):
  y=np.empty((n,6),int);h=r.random((n,3))<(.8 if shift else .2)
  for j in range(3):
   p=r.choice(4,n,p=[.5,.25,.15,.1]);p[r.random(n)<(.08 if new else 0)]=4;dom=(2*p+3*h[:,j]+j)%6;c=dom.copy();tail=r.random(n);c[(tail>=.65)&(tail<.85)]=(c[(tail>=.65)&(tail<.85)]+1)%6;c[tail>=.85]=r.integers(6,size=int((tail>=.85).sum()));c[r.random(n)<(.08 if new else 0)]=6;y[:,2*j]=p;y[:,2*j+1]=c
  if force_new:
   idx=r.integers(6,size=n);y[np.arange(n),idx]=np.array(OLD)[idx]
  if held:y[:,0]=1;y[:,1]=3
  else:y[(y[:,0]==1)&(y[:,1]==3),1]=4
  x=np.zeros((n,D))
  for j in range(6):
   x+=code[j,y[:,j]]@mix[j]
   if shift:x+=drift[j,y[:,j]]
  x+=h@contextvec+r.normal(0,.8,size=x.shape);x=np.tanh(.6*x)+.3*x
  return x,y,h
 def observe(x,y,h):
  p=.78-.04*y+.08*(x[:,:6]>0)-.12*np.repeat(h,2,axis=1);return np.where(r.random(y.shape)<np.clip(p,.15,.95),y,-1)
 xa,ya,ha=sample(A);xb,yb,hb=sample(B,new=True,shift=True);oa=observe(xa,ya,ha);ob=observe(xb,yb,hb)
 for j,k in enumerate(OLD):
  ix=r.permutation(np.flatnonzero(ob[:,j]==k));assert len(ix)>=16;ob[ix[16:],j]=-1
 del ya,ha,hb
 v1,c1,_=sample(2000,new=True,shift=True);v2,c2,_=sample(2000,held=True);xv=np.r_[v1,v2];yv=np.r_[c1,c2];del v1,c1,v2,c2
 parts=[sample(2000),sample(2000,shift=True),sample(2000,held=True),sample(2000,new=True,shift=True,force_new=True)];xt=np.concatenate([q[0]for q in parts]);yt=np.concatenate([q[1]for q in parts]);del parts
 mu=xa.mean(0);sd=np.maximum(xa.std(0),1e-8)
 for x in (xa,xb,xv,xt):x-=mu;x/=sd
 return xa,oa,xb,ob,yb,xv,yv,xt,yt

def aug(x):return np.column_stack((x,np.ones(len(x))))
def stats(x,o):
 a=aug(x);G=[];b=[]
 for j,k in enumerate(K):
  m=o[:,j]>=0;z=a[m];G.append(z.T@z);b.append(z.T@np.eye(k)[o[m,j]])
 return G,b

def weight(g,b):
 n=b[-1];assert np.all(n>0);mu=b[:-1]/n;cv=(g[:-1,:-1]-b[:-1]@mu.T)/n.sum();cv=(cv+cv.T)*.5;S=.9*cv+np.eye(D)*(.1*np.trace(cv)/D+1e-8);w=np.linalg.solve(S,mu);return np.vstack((w,-.5*np.sum(mu*w,0)))
def counts(o):
 out=[]
 for j in range(0,6,2):
  m=(o[:,j]>=0)&(o[:,j+1]>=0);z=np.zeros((K[j],K[j+1]),np.int64);np.add.at(z,(o[m,j],o[m,j+1]),1);out.append(z)
 return out

def relation(C):
 p=(C+1)/(C+1).sum(1,keepdims=True);m=(C.sum(0)+C.shape[0]);m=m/m.sum();f=np.clip(np.sqrt(p/m),.25,4);f[C.sum(1)<32]=1;return f

def pair_probs(W,C,x,dependent):
 P=[softmax(aug(x)@w,axis=1)for w in W];out=[]
 for k in range(3):
  z=P[2*k][:,:,None]*P[2*k+1][:,None,:]
  if dependent:z=z*relation(C[k])[None,:,:];z/=z.sum((1,2),keepdims=True)
  out.append(z)
 return out,P

def from_joint(J):
 p=[];conf=[]
 for z in J:
  a=z.reshape(len(z),-1);i=a.argmax(1);p.extend([i//z.shape[2],i%z.shape[2]]);conf.append(a[np.arange(len(a)),i])
 return np.column_stack(p),np.column_stack(conf)
class Ledger:
 def __init__(self,x,o,G,b,C):self.x=x.copy();self.x.flags.writeable=False;self.o=o.copy();self.G=[v.copy()for v in G];self.b=[v.copy()for v in b];self.C=[v.copy()for v in C];self.admitted=False
 def append(self):
  if self.admitted:raise ValueError('duplicate append')
  g,b=stats(self.x,self.o);c=counts(self.o)
  for j in range(6):self.G[j]+=g[j];self.b[j]+=b[j]
  for k in range(3):self.C[k]+=c[k]
  self.admitted=True
 def change(self,uid,j,old,row,y):
  i=uid-A
  if not self.admitted or not 0<=i<len(self.x)or not 0<=j<6 or type(old)is not int or old<0 or int(self.o[i,j])!=old or not -1<=y<K[j]or y==old or row.dtype!=self.x.dtype or row.shape!=(D,)or row.tobytes()!=self.x[i].tobytes():raise ValueError('foreign or stale event')
  a=np.r_[self.x[i],1.];k=j//2;pair=self.o[i,2*k:2*k+2].copy()
  if np.all(pair>=0):self.C[k][tuple(pair)]-=1
  self.b[j][:,old]-=a
  if y<0:self.G[j]-=np.outer(a,a)
  else:self.b[j][:,y]+=a
  self.o[i,j]=y;pair=self.o[i,2*k:2*k+2]
  if np.all(pair>=0):self.C[k][tuple(pair)]+=1
 def horizon(self):return self.x.nbytes+self.o.nbytes+len(self.x)*8
class Endpoint:
 def __init__(self,y,o):self._y=y.copy();self.o=o.copy();self.used=0
 def reveal(self,ids,j):
  if len(set(ids))!=len(ids)or self.used+len(ids)>384 or np.any(self.o[ids,j]>=0):raise ValueError('duplicate/budget')
  y=self._y[ids,j].copy();self.o[ids,j]=y;self.used+=len(ids);return y

def active_select(policy,x,o,ids,j,W,C,rng,n):
 if policy=='random':return rng.permutation(ids)[:n]
 p=softmax(aug(x[ids])@W[j],axis=1);ent=-np.sum(p*np.log(np.maximum(p,1e-300)),axis=1)/np.log(p.shape[1]);
 if policy=='entropy':return ids[np.argsort(-ent,kind='stable')[:n]]
 k=j//2;other=j^1;mask=o[ids,other]>=0;ids=ids[mask];p=p[mask];
 if not len(ids):return ids
 table=C[k] if j%2 else C[k].T;rows=table[o[ids,other]];cond=(rows+1)/(rows+1).sum(1,keepdims=True);tv=.5*np.abs(p-cond).sum(1);rare=np.sum(p/np.sqrt(rows+1),1);score=.5*rankdata(tv)/len(ids)+.5*rankdata(rare)/len(ids);return ids[np.argsort(-score,kind='stable')[:n]]
def add_query(G,b,C,o,x,ids,j,y):
 a=aug(x[ids]);G[j]+=a.T@a;b[j]+=a.T@np.eye(K[j])[y];o[ids,j]=y;k=j//2;m=(o[ids,2*k]>=0)&(o[ids,2*k+1]>=0);q=ids[m];np.add.at(C[k],(o[q,2*k],o[q,2*k+1]),1);return int(m.sum())
def fit_joint(x,o,axes,cap=None):
 m=np.all(o[:,axes]>=0,axis=1);Y=o[m][:,axes];z=x[m];u,inv,n=np.unique(Y,axis=0,return_inverse=True,return_counts=True)
 if cap is not None:
  chosen=np.argsort(-n,kind='stable');chosen=chosen[n[chosen]>=4][:cap];keep=np.isin(inv,chosen);z=z[keep];Y=Y[keep];u,inv,n=np.unique(Y,axis=0,return_inverse=True,return_counts=True)
 a=aug(z);g=a.T@a;b=a.T@np.eye(len(u))[inv];return u,weight(g,b),len(z)
def pair_joint(x,o,q):
 out=[];support=[]
 for k in range(3):
  u,w,n=fit_joint(x,o,[2*k,2*k+1]);v=softmax(aug(q)@w,axis=1);z=np.zeros((len(q),K[2*k],K[2*k+1]));z[:,u[:,0],u[:,1]]=v;out.append(z);support.append(n)
 return out,support
def global_joint(x,o,q):
 u,w,n=fit_joint(x,o,list(range(6)),128);v=softmax(aug(q)@w,axis=1);out=[]
 for k in range(3):
  z=np.zeros((len(q),K[2*k],K[2*k+1]));
  for i,t in enumerate(u):z[:,t[2*k],t[2*k+1]]+=v[:,i]
  out.append(z)
 return out,u[v.argmax(1)],n,len(u)
def calibrate(J,y,C):
 p,conf=from_joint(J);cuts=[];meta=[]
 for k in range(3):
  known=C[k][y[:,2*k],y[:,2*k+1]]>0;uk=~known;eligible=C[k][p[:,2*k],p[:,2*k+1]]>0;true=np.all(p[:,2*k:2*k+2]==y[:,2*k:2*k+2],axis=1)
  if not uk.any()or not known.any():cuts.append(np.inf);meta.append(dict(known=int(known.sum()),unknown=int(uk.sum()),assessed=False));continue
  best=None
  for t in np.r_[-np.inf,np.unique(np.quantile(conf[:,k],np.linspace(0,1,101))),np.inf]:
   a=eligible&(conf[:,k]>=t);fa=float(np.mean(a[uk]));good=int(np.sum(a&known&true));key=(fa<=.15,good if fa<=.15 else -fa,-fa,float(t))
   if best is None or key>best[0]:best=(key,float(t),fa)
  cuts.append(best[1]);meta.append(dict(known=int(known.sum()),unknown=int(uk.sum()),assessed=True,val_fa=best[2]))
 return cuts,meta

def measure(J,y,C,cuts,forced=None):
 p,conf=from_joint(J);corr=p==y;unknown=[];accept=[];partial=[]
 for k in range(3):
  uk=C[k][y[:,2*k],y[:,2*k+1]]==0;a=(C[k][p[:,2*k],p[:,2*k+1]]>0)&(conf[:,k]>=cuts[k]);unknown.append(uk);accept.append(a);partial.append(corr[:,2*k]&~a)
 u=np.column_stack(unknown);a=np.column_stack(accept);pa=np.column_stack(partial);new=y==np.array(OLD);return dict(axis_acc=float(corr.mean()),pair_acc=float(corr.reshape(len(y),3,2).all(2).mean()),exact_tuple=float(corr.all(1).mean()),global_argmax_exact=float(np.mean(np.all(forced==y,1)))if forced is not None else None,new_recall=float(corr[new].mean())if new.any()else None,unknown_pairs=int(u.sum()),unknown_pair_false_accept=float(np.mean(a[u]))if u.any()else None,unknown_parent_correct_refusal=float(np.mean(pa[u]))if u.any()else None),corr

def all_models(x,o,W,C,q):
 flat,_=pair_probs(W,C,q,False);dep,_=pair_probs(W,C,q,True);pair,s=pair_joint(x,o,q);glob,forced,n,nclasses=global_joint(x,o,q);return {'flat':(flat,None),'dependent':(dep,None),'pair_joint':(pair,None),'global':(glob,forced)},dict(pair_complete=s,global_complete_used=n,global_classes=nclasses)
def evaluate_models(x,o,W,C,xv,yv,xt,yt):
 v,_=all_models(x,o,W,C,xv);z,support=all_models(x,o,W,C,xt);out={};corr={}
 for name,(J,forced)in z.items():
  cuts,meta=calibrate(v[name][0],yv,C);r={}
  for key,sl in [('old',slice(0,2000)),('hidden_shift',slice(2000,4000)),('heldout_edge',slice(4000,6000)),('new',slice(6000,8000))]:r[key],co=measure([a[sl]for a in J],yt[sl],C,cuts,forced[sl]if forced is not None else None);corr[(name,key)]=co
  out[name]=dict(regions=r,calibration=meta)
 return out,corr,support

def run(seed):
 xa,oa,xb,ob,yb,xv,yv,xt,yt=world(seed);rng=np.random.default_rng(seed+1000);wrong=ob.copy();events=[]
 for j,k in enumerate(K):
  ix=rng.permutation(np.flatnonzero((ob[:,j]>=0)&(ob[:,j]<OLD[j])))[:128]
  for i in ix[:64]:v=int(ob[i,j]);bad=(v+1)%k;wrong[i,j]=bad;events.append((int(i),j,bad,v))
  for i in ix[64:]:events.append((int(i),j,int(ob[i,j]),-1))
 # A old heads initially have missing new class. stats only, no solve until B.
 G,b=stats(xa,oa);C=counts(oa);L=Ledger(xb,wrong,G,b,C);L.append();neg=0
 try:L.append()
 except ValueError:neg+=1
 i,j,e,n=events[0];other=[(g.tobytes(),v.tobytes())for k,(g,v)in enumerate(zip(L.G,L.b))if k!=j];L.change(A+i,j,e,xb[i],n);assert other==[(g.tobytes(),v.tobytes())for k,(g,v)in enumerate(zip(L.G,L.b))if k!=j]
 for args in [(A+i,j,e,xb[i],n),(A-1,j,e,xb[i],n),(A+i,j,n,xb[i]+1,e)]:
  try:L.change(*args)
  except ValueError:neg+=1
 mi,mj=map(int,np.argwhere(L.o<0)[0]);
 try:L.change(A+mi,mj,-1,xb[mi],0)
 except ValueError:neg+=1
 assert neg==5
 for i,j,e,n in events[1:]:L.change(A+i,j,e,xb[i],n)
 assert all(np.sum(L.o[:,j]==OLD[j])==16 for j in range(6));W=[weight(g,b)for g,b in zip(L.G,L.b)];both=np.r_[xa,xb];labels=np.r_[oa,L.o];rg,rb=stats(both,labels);rc=counts(labels);assert all(np.array_equal(a,b)for a,b in zip(rc,L.C));delta=max(float(np.max(np.abs(a-b)))for a,b in zip([weight(g,b)for g,b in zip(rg,rb)],W));assert delta<1e-8
 initial,corr,support=evaluate_models(both,labels,W,L.C,xv,yv,xt,yt);rng=np.random.default_rng(seed+3000);pool=[np.sort(rng.permutation(np.flatnonzero(L.o[:,j]<0))[:1024])for j in range(6)];results={}
 for policy in POL:
  t=time.perf_counter();G=[x.copy()for x in L.G];b=[x.copy()for x in L.b];C=[x.copy()for x in L.C];w=[x.copy()for x in W];o=L.o.copy();E=Endpoint(yb,o);r=np.random.default_rng(seed+4000);paired=new=0;untouched=0
  for wave in range(4):
   for j in range(6):
    ids=pool[j][o[pool[j],j]<0];q=active_select(policy,xb,o,ids,j,w,C,r,16);v=E.reveal(q,j);new+=int(np.sum(v==OLD[j]));old=[(G[k].tobytes(),b[k].tobytes(),w[k].tobytes())for k in range(6)if k!=j];paired+=add_query(G,b,C,o,xb,q,j,v);w[j]=weight(G[j],b[j]);assert old==[(G[k].tobytes(),b[k].tobytes(),w[k].tobytes())for k in range(6)if k!=j];untouched+=1
  wall=time.perf_counter()-t;final=np.r_[oa,o];g2,b2=stats(both,final);c2=counts(final);assert all(np.array_equal(a,b)for a,b in zip(c2,C));delta2=max(float(np.max(np.abs(a-b)))for a,b in zip([weight(g,b)for g,b in zip(g2,b2)],w));assert delta2<1e-8
  out,after,s=evaluate_models(both,final,w,C,xv,yv,xt,yt)
  for name in out:
   for region in out[name]['regions']:
    a=corr[(name,region)];z=after[(name,region)];out[name]['regions'][region]['old_anchor']=int(a.sum());out[name]['regions'][region]['old_retained']=int(np.sum(a&z))
  results[policy]=dict(used=E.used,paired=paired,new=new,selection_update_s=wall,untouched=untouched,replay_delta=delta2,support=s,models=out)
 return dict(seed=seed,initial=initial,initial_support=support,final=results,ledger_horizon=L.horizon(),corrected=384,retracted=384,negative_controls=neg,initial_replay_delta=delta,stats_bytes=sum(v.nbytes for v in L.G+L.b+L.C),inference_bytes=sum(v.nbytes for v in W+L.C))
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();t=time.perf_counter();rows=[]
 for s in SEEDS:
  r=run(s);rows.append(r);print(s,{k:(v['used'],v['paired'],v['new'],round(v['models']['dependent']['regions']['heldout_edge']['pair_acc'],4))for k,v in r['final'].items()},flush=True)
 a.out.write_text(json.dumps(dict(synthetic=True,sources_per_seed=60000,rows=rows,runtime_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
