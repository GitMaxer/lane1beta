"""Active coordinate interventions. Sparse axis hypothesis is explicitly empirical."""
import numpy as np, itertools, json, hashlib, time
from virtual_geometry import A,V,D,rref_many
SEEDS=(9203,9209,9221,9227,9239,9241);DOSES=(64,96,128,181,256);P=5
def feats(x,axes):
 x=np.asarray(x);f=np.zeros((len(x),len(axes)*V+1),np.int64);f[:,-1]=1
 if len(axes):f[np.arange(len(x))[:,None],np.arange(len(axes))[None,:]*V+x[:,axes]]=1
 return f

class Candidate:
 def __init__(self,x,y,vx,vy,axes,mingate):
  self.axes=list(axes);self.p=P;self.h=0;self.rank=0;self.qualified=0
  self.R=np.zeros((0,0),np.int8);self.B=np.zeros((0,0),np.int8);self.inv=np.zeros((0,P),np.int8)
  if np.any(y[:,0]!=y[:,1]):return
  F=feats(x,self.axes);Q=feats(vx,self.axes);d=F.shape[1]
  maps=np.asarray([(0,)+s for s in itertools.permutations(range(1,P))])
  z,piv=rref_many(F,maps[:,y[:,0]].T,P);self.rank=len(piv)
  valid=np.all(z[len(piv):,d:]==0,axis=0)
  if not valid.any():return
  inv=np.argsort(maps[valid],axis=1)
  R=np.eye(d,dtype=np.int64);R[piv]-=z[:len(piv),:d];R%=P
  B=np.zeros((d,len(inv)),np.int64);B[piv]=z[:len(piv),d:][:,valid]
  known=(Q@R%P==0).all(1);vyhat=inv[np.arange(len(inv))[None,:],Q@B%P]
  self.qualified=int(known.sum())
  if self.qualified<mingate:return
  keep=np.all(~known[:,None]|((vyhat==vy[:,0,None])&(vyhat==vy[:,1,None])),axis=0)
  self.R=R.astype(np.int8);self.B=B[:,keep].astype(np.int8);self.inv=inv[keep].astype(np.int8);self.h=len(self.inv)
 @property
 def nbytes(self):return self.R.nbytes+self.B.nbytes+self.inv.nbytes
 def predict(self,x):
  if not self.h:return np.full(len(x),-1,dtype=int)
  q=feats(x,self.axes)
  known=(q@self.R.astype(np.int64)%P==0).all(1)
  y=self.inv[np.arange(self.h)[None,:],q@self.B.astype(np.int64)%P]
  return np.where(known&(y==y[:,0,None]).all(1),y[:,0],-1)

class Plant:
 def __init__(self,seed):
  r=np.random.default_rng(seed)
  self.maps=r.permutation(P)[None,:].repeat(6,0)
  for i in range(6):self.maps[i]=r.permutation(P)
  self.w=r.integers(0,P,(A,V));self.s=r.integers(0,P,(A,V));self.active=tuple(sorted(r.choice(A,3,replace=False)))
  self.s[[i for i in range(A)if i not in self.active]]=0
  self.rare_axis=int(r.integers(A));self.rare_value=int(r.integers(V));self.const=int(r.integers(P))
 def observe(self,x,f):
  x=np.asarray(x);a=int(sum(self.s[i,v] for i,v in enumerate(x))%P)
  b=int(sum(self.w[i,v] for i,v in enumerate(x))%P)
  z=(a,int(x[self.rare_axis]==self.rare_value),b,a if x[0]<8 else b,self.const,b)[f]
  out=int(self.maps[f,z]);alt=int(self.maps[f,(z+1)%P]) if f==5 else out
  return (out,alt)

def init(seed):
 r=np.random.default_rng(seed+9941);anchor=tuple(r.integers(0,V,A));orders=[]
 for i in range(A):orders.append(tuple(int(v) for v in r.permutation(V) if v!=anchor[i]))
 def q(i,v):
  a=list(anchor);a[i]=v;return tuple(a)
 anchored={q(i,v)for i in range(A)for v in orders[i]};anchored.add(anchor)
 x=[]
 while len(x)<1024:
  z=tuple(r.integers(0,V,A))
  if z not in anchored and z not in x:x.append(z)
 return anchor,orders,x[:256],x[256:384],x[384:896]

def acquire(anchor,orders,random_pool,mode,observe):
 selected=[];ys=[];remaining=[list(t)for t in orders];active=set()
 def read(z):
  assert z not in selected;selected.append(z);ys.append(observe(z))
 def step(i):
  x=list(anchor);x[i]=remaining[i].pop(0);read(tuple(x))
  if ys[-1]!=ys[0]:active.add(i)
 if mode=='random':
  for x in random_pool:read(x)
  return selected,ys,[[] for _ in selected]
 read(anchor);history=[[]]
 if mode=='rank':
  for i in range(A):
   while remaining[i]:step(i);history.append(sorted(active))
 else:
  for i in range(A):
   for j in range(2):step(i);history.append(sorted(active))
  while any(remaining):
   order=[i for i in range(A)if i in active and remaining[i]] or [i for i in range(A)if remaining[i]]
   for i in order:
    if remaining[i]:step(i);history.append(sorted(active))
 for z in random_pool:
  if len(selected)==256:break
  read(z);history.append(sorted(active))
 return selected,ys,history

def run(seed):
 plant=Plant(seed);anchor,orders,pool,val,test=init(seed);v=np.array(val);t=np.array(test)
 for family in range(6):
  # Predecl actual physical source interface. Only acquisition observations
  # recorded by selector; qualification/test queried later outside selector.
  obs=lambda x:plant.observe(x,family)
  paths={}
  for mode in ('random','rank','adaptive'):
   path,ys,h=acquire(anchor,orders,pool,mode,obs)
   assert len(path)==256 and not(set(path)&(set(val)|set(test)))
   paths[mode]=(path,ys,h)
  vy=np.asarray([obs(x)for x in val]);ty=np.asarray([obs(x)for x in test])
  for mode,(path,ys,h) in paths.items():
   for budget in DOSES:
    x=np.asarray(path[:budget]);y=np.asarray(ys[:budget]);axes=list(range(A))
    variants=[('general',axes)]
    if mode=='adaptive':variants.append(('sparse',h[budget-1]))
    for law,aa in variants:
     t0=time.perf_counter();m=Candidate(x,y,v,vy,aa,32 if law=='sparse' else 0);fit=time.perf_counter()-t0
     pred=m.predict(t);valid=ty[:,0]==ty[:,1]
     correct=int(((pred==ty[:,0])&valid).sum());wrong=int(((pred>=0)&((pred!=ty[:,0])|~valid)).sum());refuse=int((pred<0).sum())
     yield dict(seed=seed,family=family,mode=mode,law=law,budget=budget,rank=m.rank,axes=aa,qualified=m.qualified,
       hypotheses=m.h,correct=correct,wrong=wrong,refusal=refuse,bytes=m.nbytes,fit_s=fit,
       path_sha=hashlib.sha256(np.asarray(path[:budget],dtype=np.uint8).tobytes()).hexdigest(),
       label_sha=hashlib.sha256(np.asarray(ys[:budget],dtype=np.uint8).tobytes()).hexdigest())
if __name__=='__main__':
 for seed in SEEDS:
  for row in run(seed):print(json.dumps(row,separators=(',',':'),sort_keys=True),flush=True)
