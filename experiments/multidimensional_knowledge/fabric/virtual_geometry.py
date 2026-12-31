"""Finite categorical algebra over a virtual 12-D coordinate chart."""
import itertools,json,time,resource
import numpy as np
A=12;V=16;D=A*V;CARDS=(5,5,2,5,5,5,5)
SEEDS=(8101,8111,8117,8123)
def features(x):
 x=np.asarray(x);f=np.zeros((len(x),D),np.int64)
 f[np.arange(len(x))[:,None],np.arange(A)[None,:]*V+x]=1;return f

def rref_many(X,Y,p):
 z=np.column_stack([X,Y]).copy()%p; piv=[];row=0
 for c in range(X.shape[1]):
  ids=np.flatnonzero(z[row:,c])
  if len(ids)==0:continue
  j=row+ids[0];z[[row,j]]=z[[j,row]]
  z[row]=(z[row]*pow(int(z[row,c]),-1,p))%p
  z[:row]=(z[:row]-z[:row,c,None]*z[row])%p
  z[row+1:]=(z[row+1:]-z[row+1:,c,None]*z[row])%p
  piv.append(c);row+=1
  if row==len(z):break
 return z,np.array(piv,dtype=int)

class Algebra:
 def __init__(self,x,y,p,vx,vy):
  self.p=p;self.res=np.zeros((0,0),np.int8);self.values=np.zeros((0,0),np.int8);self.inverse=np.zeros((0,p),np.int8);self.rank=0
  if np.any(y[:,0]!=y[:,1]):return
  maps=np.asarray([(0,)+tail for tail in itertools.permutations(range(1,p))]);F=features(x);Vf=features(vx)
  z,piv=rref_many(F,maps[:,y[:,0]].T,p);self.rank=len(piv)
  valid=np.all(z[len(piv):,D:]==0,axis=0)
  if not valid.any():return
  inv=np.argsort(maps[valid],axis=1)
  row=z[:len(piv),:D];b=z[:len(piv),D:][:,valid]
  # The residual/solution contribution of each coordinate atom.
  R=np.eye(D,dtype=np.int64);R[piv]-=row;R%=p
  B=np.zeros((D,len(inv)),np.int64);B[piv]=b
  vres=(Vf@R)%p;vs=(Vf@B)%p
  known=np.all(vres==0,axis=1)
  q=inv[np.arange(len(inv))[None,:],vs]
  keep=np.all(~known[:,None]|((q==vy[:,0,None])&(q==vy[:,1,None])),axis=0)
  if not keep.any():return
  self.res=R.astype(np.int8);self.values=B[:,keep].astype(np.int8);self.inverse=inv[keep].astype(np.int8)
 @property
 def bytes(self):return self.res.nbytes+self.values.nbytes+self.inverse.nbytes
 def point(self,x):
  if not len(self.inverse):return np.full(len(x),-1,dtype=int)
  idx=np.arange(A)[None,:]*V+np.asarray(x)
  r=self.res[idx].sum(1)%self.p;b=self.values[idx].sum(1)%self.p
  y=self.inverse[np.arange(len(self.inverse))[None,:],b]
  valid=(r==0).all(1)&(y==y[:,0,None]).all(1)
  return np.where(valid,y[:,0],-1)
 def partial(self,sets):
  if not len(self.inverse) or any(not len(s) for s in sets): return -1
  ids=[np.asarray(s)+i*V for i,s in enumerate(sets)];base=np.asarray([s[0] for s in ids])
  if np.any(self.res[base].sum(0)%self.p):return -1
  # The per-axis atom differences must be zero in BOTH quotient residual
  # and RHS. Necessary/sufficient by linearity, no Cartesian enumeration.
  for s in ids:
   if not np.all(self.res[s]==self.res[s[0]]):return -1
   if not np.all(self.values[s]==self.values[s[0]]):return -1
  z=self.values[base].sum(0)%self.p;y=self.inverse[np.arange(len(self.inverse)),z]
  return int(y[0]) if np.all(y==y[0]) else -1

class World:
 def __init__(self,seed):
  self.r=np.random.default_rng(seed)
  self.maps=[self.r.permutation(p) for p in CARDS]
  self.weights=[self.r.integers(0,p,(A,V)) for p in CARDS[:3]]
  self.weights[0][[0,2,4,5,7,8,10,11]]=0
  self.const=int(self.r.integers(5));self.random={}
 def endpoint(self,x):
  x=np.asarray(x)
  y=np.array([sum(w[i,row[i]] for i in range(A))%p for row in x for p,w in zip(CARDS,self.weights)]).reshape(len(x),3)
  piece=np.where(x[:,0]<8,y[:,0],y[:,1])
  arbitrary=[]
  for row in x:
   k=tuple(row)
   if k not in self.random:self.random[k]=int(self.r.integers(5))
   arbitrary.append(self.random[k])
  z=np.column_stack([y,np.full(len(x),self.const),piece,arbitrary,y[:,1]])
  a=np.column_stack([m[z[:,i]] for i,m in enumerate(self.maps)])
  # two source event receipts, hidden conflict never consistent.
  b=a.copy();b[:,-1]=self.maps[-1][(z[:,-1]+1)%5]
  return np.stack([a,b],axis=1)
 def true_partial(self,sets,r):
  if r in (5,6):return None
  if r==3:return int(self.maps[3][self.const])
  if r in (0,1,2):
   w=self.weights[r];p=CARDS[r]
   vals=[set(int(w[i,v]) for v in s) for i,s in enumerate(sets)]
   return int(self.maps[r][sum(next(iter(v)) for v in vals)%p]) if all(len(v)==1 for v in vals) else None
  # Piecewise relation true within a branch; enumerate here only bounded
  # partial query in metrics, or reason analytically for arbitrary products.
  branch=set(int(v>=8)for v in sets[0]);vals=[]
  for b in branch:
   restricted=[tuple(v for v in sets[0] if int(v>=8)==b)]+list(sets[1:])
   v=self.true_partial(restricted,b)
   if v is None:return None
   # maps differ for families; invert their observed output permutation.
   raw=int(np.flatnonzero(self.maps[b]==v)[0]);vals.append(int(self.maps[4][raw]))
  return vals[0] if len(set(vals))==1 else None

def partial_sets(x,mode,rng):
 s=[(int(v),) for v in x]
 if mode=='four':idx=rng.choice(A,4,replace=False)
 elif mode=='one':idx=[int(rng.integers(A))]
 elif mode=='all':idx=list(range(A))
 else:idx=[]
 for i in idx:
  s[i]=tuple(range(V)) if mode in ('one','all') else tuple(sorted(set([int(x[i]),int((x[i]+1)%V),int((x[i]+3)%V)])))
 return s

def run(seed):
 try:
  from sklearn.linear_model import LogisticRegression
 except ImportError as exc:
  raise RuntimeError("The dense direct-logistic baseline requires optional scikit-learn.") from exc
 t=time.perf_counter();w=World(seed);r=np.random.default_rng(seed+12311)
 x=r.integers(0,V,(4480,A));assert len(set(map(tuple,x)))==len(x)
 y=w.endpoint(x);fit=np.arange(256);val=np.arange(256,384);test=np.arange(384,4480)
 testx=x[test];testy=y[test]
 records=[]
 for dose in (128,256):
  ids=fit[:dose];start=time.perf_counter()
  models=[Algebra(x[ids],y[ids,:,k],p,x[val],y[val,:,k]) for k,p in enumerate(CARDS)]
  fit_s=time.perf_counter()-start;start=time.perf_counter()
  point=np.stack([m.point(testx)for m in models],1)
  query_s=time.perf_counter()-start;counts={}
  for k in range(7):
   z=point[:,k];tgt=testy[:,0,k];supported=testy[:,0,k]==testy[:,1,k]
   counts[str(k)]=[int(((z==tgt)&supported).sum()),int(((z>=0)&(z!=tgt)&supported).sum()),int(((z>=0)&~supported).sum()),int((z<0).sum())]
  # Fixed direct logistic comparison, same observed fit, no extra labels.
  dense=[]
  for k in range(7):
   yy=y[ids,0,k]
   if np.any(yy!=y[ids,1,k]):pred=np.full(len(test),-1)
   elif len(set(yy))==1:pred=np.full(len(test),yy[0])
   else:pred=LogisticRegression(C=1,max_iter=300).fit(features(x[ids]),yy).predict(features(testx))
   good=(testy[:,0,k]==testy[:,1,k])
   dense.append([int(((pred==testy[:,0,k])&good).sum()),int(((pred>=0)&(pred!=testy[:,0,k])&good).sum()),int(((pred>=0)&~good).sum()),int((pred<0).sum())])
  partial={};proof=0
  for mode in ('four','one','all'):
   C=np.zeros((7,4),int);latency=0
   for idx,z in enumerate(testx[:512]):
    sets=partial_sets(z,mode,r);st=time.perf_counter()
    preds=[m.partial(sets)for m in models];latency+=time.perf_counter()-st
    if mode=='four' and idx<64:
     enumerated=np.array(list(itertools.product(*sets)))
     for m,pred in zip(models,preds):
      vals=set(m.point(enumerated));ref=next(iter(vals)) if len(vals)==1 and -1 not in vals else -1
      assert pred==ref;proof+=1
    for k,pred in enumerate(preds):
     val_true=w.true_partial(sets,k);j=3 if pred<0 else 2 if val_true is None else 0 if pred==val_true else 1;C[k,j]+=1
   partial[mode]={'counts':C.tolist(),'seconds':latency}
  # Indistinguishable irregular true law flips the first actually predicted
  # heldout endpoint; acquisition and qualification unchanged. No claim
  # finite row span establishes law outside observed rows.
  admitted=np.flatnonzero(point[:,0]>=0)
  records.append(dict(seed=seed,dose=dose,virtual=int(V**A),fit_s=fit_s,point_s=query_s,counts=counts,dense=dense,partial=partial,
    model_bytes=[m.bytes for m in models],ranks=[m.rank for m in models],hypotheses=[len(m.inverse)for m in models],
    proof_checks=proof,adversarial_wrong=int(len(admitted)>0),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 return records
if __name__=='__main__':
 for seed in SEEDS:
  for row in run(seed):print(json.dumps(row,separators=(',',':'),sort_keys=True),flush=True)
