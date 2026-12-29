"""A25 weakly supervised unnamed factor discovery; synthetic evidence only."""
import argparse,json,resource,time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sklearn.cluster import KMeans
AX=6;D=72;R=4;OLD=6;SEEDS=(571,577);PARENT=np.array([0,0,1,1,2,2,0,1,2])
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def world(seed,entangled):
 rng=np.random.default_rng(seed);Q=np.linalg.qr(rng.normal(size=(D,AX*R)),mode='reduced')[0];bases=[Q[:,j*R:(j+1)*R]for j in range(AX)];code=rng.normal(size=(AX,9,R));common=rng.normal(size=(D,R));common=np.linalg.qr(common)[0];inter=rng.normal(size=(R,D))/np.sqrt(R)
 if entangled:bases=[np.linalg.qr(q+.55*common)[0]for q in bases]
 def labels(n,kind='old',axis=None):
  y=rng.integers(OLD,size=(n,AX));bad=(y[:,0]==1)&(y[:,1]==2)
  while bad.any():y[bad,1]=rng.integers(OLD,size=int(bad.sum()));bad=(y[:,0]==1)&(y[:,1]==2)
  if kind=='held':y[:,0]=1;y[:,1]=2
  if kind in ('new','val_unknown','test_unknown'):
   idx=rng.integers(AX,size=n)if axis is None else np.full(n,axis);y[np.arange(n),idx]={'new':6,'val_unknown':7,'test_unknown':8}[kind]
  return y
 def render(y,nuis):
  x=nuis.copy()
  for j in range(AX):x+=code[j,y[:,j]]@bases[j].T
  if entangled:x+=.3*(code[0,y[:,0]]*code[1,y[:,1]])@inter;x=np.tanh(.8*x)+.2*x
  return x+rng.normal(0,.14,size=x.shape)
 def samples(n,kind='old',axis=None):
  y=labels(n,kind,axis);return render(y,rng.normal(0,.23,size=(n,D))),y
 def pair(n,kind):
  y=labels(n,'held'if kind=='held_single'else 'old');z=y.copy();a=rng.integers(AX,size=n);nuis=rng.normal(0,.23,size=(n,D));nuis2=nuis.copy()
  if kind not in ('nochange','nuisance'):
   z[np.arange(n),a]=(y[np.arange(n),a]+rng.integers(1,OLD,size=n))%OLD
   if kind=='multi':b=(a+rng.integers(1,AX,size=n))%AX;z[np.arange(n),b]=(y[np.arange(n),b]+rng.integers(1,OLD,size=n))%OLD
   if kind=='new_single':z[np.arange(n),a]=8
   if kind not in ('held_single','new_single'):
    # Keep training and ordinary witness contexts free of the withheld pair.
    bad=(z[:,0]==1)&(z[:,1]==2);rows=np.flatnonzero(bad)
    for i in rows:
     for j in ([int(a[i])]if kind!='multi'else [int(a[i]),int(b[i])]):
      if j in (0,1):
       forbidden=1 if j==0 else 2;opts=[v for v in range(OLD)if v!=y[i,j]and v!=forbidden];z[i,j]=opts[0];break
    assert not np.any((z[:,0]==1)&(z[:,1]==2))
   assert np.all(np.sum(z!=y,axis=1)==(2 if kind=='multi'else 1))
  if kind=='nuisance':nuis2=rng.normal(0,.23,size=nuis.shape)
  return render(z,nuis2)-render(y,nuis),a
 return samples,pair

def align(U,x,y):
 scores=np.zeros((AX,AX))
 for i,u in enumerate(U):
  z=x@u;allmean=z.mean(0);total=np.sum((z-allmean)**2)
  for j in range(AX):scores[i,j]=sum(len(z[y[:,j]==c])*np.sum((z[y[:,j]==c].mean(0)-allmean)**2)for c in range(OLD))/max(total,1e-12)
 rows,cols=linear_sum_assignment(-scores);out=[None]*AX
 for i,j in zip(rows,cols):out[j]=U[i]
 return out,float(scores[rows,cols].mean())
def discover(diff,seed):
 z=unit(diff);v,u=np.linalg.eigh(z.T@z);P=u[:,-AX*R:];l=np.maximum(v[-AX*R:],1e-12);f=(z@P/np.sqrt(l))**2;labels=KMeans(n_clusters=AX,n_init=1,random_state=seed,max_iter=100).fit_predict(f);U=[P[:,j*R:(j+1)*R].copy()for j in range(AX)]
 for _ in range(15):
  for j in range(AX):
   x=z[labels==j];
   if len(x)>=R:_,q=np.linalg.eigh(x.T@x);U[j]=q[:,-R:]
  e=np.column_stack([np.sum((z@u)**2,1)for u in U]);labels=e.argmax(1)
 return U,P,np.bincount(labels,minlength=AX).tolist()
def supervised_sub(x,y):
 out=[]
 for j in range(AX):
  m=np.stack([x[y[:,j]==c].mean(0)for c in range(OLD)]);m-=m.mean(0);_,U=np.linalg.eigh(m.T@m);out.append(U[:,-R:])
 return out

def pair_score(U,d):
 e=np.column_stack([np.sum((d@u)**2,1)for u in U])/np.maximum(np.sum(d*d,1),1e-12)[:,None];o=np.argsort(e,axis=1);r=np.arange(len(e));return o[:,-1],e[r,o[:,-1]]-e[r,o[:,-2]]
def pair_eval(U,cal0,cal1,panels):
 _,m0=pair_score(U,cal0);_,m1=pair_score(U,cal1);cut=float(np.quantile(m0,.95));out=dict(cal_nochange_accept=float(np.mean(m0>=cut)),cal_change_accept=float(np.mean(m1>=cut)))
 for name,(x,y)in panels.items():
  p,m=pair_score(U,x);a=m>=cut;out[name]=dict(accept=float(np.mean(a)),correct=float(np.mean(p==y))if name.endswith('single')else None,correct_accepted=float(np.mean(a&(p==y)))if name.endswith('single')else None)
 return out

def aug(x):return np.column_stack((x,np.ones(len(x))))
def stats(x,y,k):a=aug(x);return a.T@a,a.T@np.eye(k)[y]
def lda(g,b):
 n=b[-1];assert np.all(n>0);mu=b[:-1]/n;cv=(g[:-1,:-1]-b[:-1]@mu.T)/n.sum();cv=(cv+cv.T)*.5;S=.9*cv+np.eye(len(cv))*(.1*np.trace(cv)/len(cv)+1e-8);w=np.linalg.solve(S,mu);return np.vstack((w,-.5*np.sum(mu*w,0)))
def predict(W,U,x):return [softmax(aug(x@u)@w,axis=1)for w,u in zip(W,U)]
def gate(P,y):
 cuts=[]
 for j,p in enumerate(P):
  pred=p.argmax(1);m=p.max(1);known=y[:,j]<p.shape[1];unknown=~known;best=None
  for t in np.r_[-np.inf,np.unique(np.quantile(m,np.linspace(0,1,101))),np.inf]:
   a=m>=t;fa=float(np.mean(a[unknown]));good=int(np.sum(a&known&(pred==y[:,j])));key=(fa<=.15,good if fa<=.15 else -fa,-fa,float(t))
   if best is None or key>best[0]:best=(key,float(t))
  cuts.append(best[1])
 return cuts

def measure(P,y,cuts):
 pred=np.column_stack([p.argmax(1)for p in P]);a=np.column_stack([p.max(1)>=t for p,t in zip(P,cuts)]);known=np.column_stack([y[:,j]<p.shape[1]for j,p in enumerate(P)]);unknown=~known;par=[]
 for p in P:par.append(np.column_stack([p[:,PARENT[:p.shape[1]]==j].sum(1)for j in range(3)]).argmax(1))
 pc=np.column_stack(par)==PARENT[y];corr=pred==y;new=y==6;return dict(axis_acc=float(corr.mean()),joint_exact=float(corr.all(1).mean()),new_recall=float(corr[new].mean())if new.any()else None,unknown_false_accept=float(a[unknown].mean())if unknown.any()else None,unknown_parent_correct_refusal=float((pc&~a)[unknown].mean())if unknown.any()else None,known_correct_accept=float((a&corr)[known].mean())if known.any()else None),corr

def run(seed,ent):
 samples,pair=world(seed,ent);d,_=pair(10000,'single');c1,_=pair(2000,'single');c0,_=pair(2000,'nochange');t=time.perf_counter();U,P,clusters=discover(d,seed);disctime=time.perf_counter()-t;xa,ya=samples(8000);rng=np.random.default_rng(seed+1000);random=np.linalg.qr(rng.normal(size=(D,AX*R)))[0];groups={'discovered':U,'pca_blocks':[P[:,j*R:(j+1)*R]for j in range(AX)],'random_blocks':[random[:,j*R:(j+1)*R]for j in range(AX)]};methods={};alignment={}
 for k,u in groups.items():methods[k],alignment[k]=align(u,xa,ya)
 methods['shared_pca']=[P]*AX;methods['supervised_rank4']=supervised_sub(xa,ya);methods['full_supervised']=[np.eye(D)]*AX
 panels={k:pair(1000,k)for k in ('held_single','new_single','multi','nochange','nuisance')};pair_out={k:pair_eval(u,c0,c1,panels)for k,u in methods.items()if k not in ('shared_pca','full_supervised')}
 B=[samples(16,'new',axis=j)[0]for j in range(AX)];ca,yca=samples(1000);cb,ycb=samples(1000,'new');cc,ycc=samples(1000,'val_unknown');xv=np.r_[ca,cb,cc];yv=np.r_[yca,ycb,ycc];tests={k:samples(1000,k)for k in ('old','held','new','test_unknown')};rows={}
 for name,U in methods.items():
  t=time.perf_counter();G=[];b=[];W=[]
  for j,u in enumerate(U):g,h=stats(xa@u,ya[:,j],OLD);G.append(g);b.append(h);W.append(lda(g,h))
  initial=time.perf_counter()-t;g0=[v.copy()for v in G];b0=[v.copy()for v in b];w0=[v.copy()for v in W];t=time.perf_counter();maxdelta=0.;untouched=0
  for j,u in enumerate(U):
   other=[(g.tobytes(),v.tobytes(),w.tobytes())for k,(g,v,w)in enumerate(zip(G,b,W))if k!=j];z=aug(B[j]@u);G[j]+=z.T@z;b[j]=np.pad(b[j],((0,0),(0,1)));b[j][:,6]+=z.sum(0);W[j]=lda(G[j],b[j]);assert other==[(g.tobytes(),v.tobytes(),w.tobytes())for k,(g,v,w)in enumerate(zip(G,b,W))if k!=j];untouched+=1;rg,rb=stats(np.r_[xa@u,B[j]@u],np.r_[ya[:,j],np.full(16,6)],7);maxdelta=max(maxdelta,float(np.max(np.abs(W[j]-lda(rg,rb)))))
  update=time.perf_counter()-t;assert maxdelta<1e-8;cut0=gate(predict(w0,U,xv),yv);cut1=gate(predict(W,U,xv),yv);out={}
  for k,(x,y)in tests.items():
   a,c0m=measure(predict(w0,U,x),y,cut0);b1,c1m=measure(predict(W,U,x),y,cut1);out[k]=dict(before=a,after=b1,old_anchor=int(c0m.sum()),old_retained=int(np.sum(c0m&c1m)))
  unique={id(u):u for u in U};rows[name]=dict(regions=out,alignment=alignment.get(name),inference_bytes=sum(u.nbytes for u in unique.values())+sum(w.nbytes for w in W),stats_bytes=sum(g.nbytes for g in G)+sum(v.nbytes for v in b),initial_fit_s=initial,partial_update_replay_s=update,untouched=untouched,replay_delta=maxdelta)
 return dict(seed=seed,entangled=ent,discovery_s=disctime,clusters=clusters,pair=pair_out,models=rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);a=ap.parse_args();t=time.perf_counter();rows=[]
 for s in SEEDS:
  for ent in (False,True):
   r=run(s,ent);rows.append(r);print(s,ent,{k:(round(v['regions']['held']['after']['joint_exact'],4),round(v['regions']['new']['after']['new_recall'],4))for k,v in r['models'].items()},flush=True)
 a.out.write_text(json.dumps(dict(synthetic=True,rows=rows,runtime_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
