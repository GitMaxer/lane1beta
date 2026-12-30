"""Detached hierarchy chart with append-only categories and scope-gated predictions."""
from dataclasses import dataclass
import hashlib,time
import numpy as np
MAX_CATEGORIES=128;MAX_CONTEXTS=16;MAX_PARTNERS=256;MAX_ROWS=200_000;RANK=3;RIDGE=.1

def frozen(x):
 a=np.ascontiguousarray(x,dtype=np.float64);return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)

def check_rows(rows,vals,n,c,k):
 x=np.asarray(rows);y=np.asarray(vals)
 if type(n)is not int or type(c)is not int or type(k)is not int or not(1<=n<=MAX_CATEGORIES and 1<=c<=MAX_CONTEXTS and 1<=k<=MAX_PARTNERS):raise ValueError('geometry')
 if x.ndim!=2 or x.shape[1]!=3 or x.dtype.kind not in 'iu' or len(x)>MAX_ROWS or np.any(x<0) or np.any(x>=np.array([n,c,k])):raise ValueError('typed rows')
 if y.shape!=(len(x),) or y.dtype.kind not in 'fiu' or not np.isfinite(y).all() or np.any(np.abs(y)>1e6):raise ValueError('finite bounded scalar')
 if len(np.unique(x,axis=0))!=len(x):raise ValueError('duplicate evidence')
 return x.astype(np.int64,copy=True),y.astype(np.float64,copy=True)

def disjoint(*rows):
 z=np.concatenate(rows,axis=0)
 if len(np.unique(z,axis=0))!=len(z):raise ValueError('evidence split overlap')

def parents_checked(p,n):
 p=np.asarray(p)
 if p.shape!=(n,) or p.dtype.kind not in 'iu' or np.any(p<0) or np.any(p>=MAX_CATEGORIES):raise ValueError('parent identities')
 return tuple(map(int,p))

def digest(*arrays):
 h=hashlib.sha256()
 for a in arrays:
  a=np.asarray(a);h.update(str(a.shape).encode());h.update(a.dtype.str.encode());h.update(a.tobytes())
 return h.hexdigest()

def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))if len(a)else float('inf')
def quantile(e):
 e=np.asarray(e);return float(np.sort(e)[min(len(e)-1,int(np.ceil(.9*(len(e)+1)))-1)]) if len(e)>=4 else None
@dataclass(frozen=True)
class Factor:
 U:np.ndarray
 V:np.ndarray
 center:np.ndarray
 def raw(self,r,slot):return self.center[slot]+np.sum(self.U[r]*self.V[slot],axis=1)
 def digest(self):return digest(self.U,self.V,self.center)
 @property
 def nbytes(self):return self.U.nbytes+self.V.nbytes+self.center.nbytes

def fit_factor(rows,vals,n,k,seed,steps=24):
 # rows=(category,flattened counterpart slot), masked ALS; no missing target fill.
 if len(rows)==0 or len(rows)*(n+k)*steps>200_000_000:raise ValueError('factor work bound')
 r,s=rows.T;counts=np.bincount(s,minlength=k);cs=np.bincount(s,weights=vals,minlength=k);center=np.divide(cs,counts,out=np.full(k,float(vals.mean())),where=counts>0)
 y=vals-center[s];rng=np.random.default_rng(seed);U=rng.normal(0,.3,(n,RANK+1));V=rng.normal(0,.3,(k,RANK+1));reg=RIDGE*np.eye(RANK+1)
 for _ in range(steps):
  for i in range(n):
   idx=r==i;A=V[s[idx]];U[i]=np.linalg.solve(A.T@A+reg,A.T@y[idx])
  for j in range(k):
   idx=s==j;A=U[r[idx]];V[j]=np.linalg.solve(A.T@A+reg,A.T@y[idx])
 return Factor(frozen(U),frozen(V),frozen(center))

def fit_prior(rows,vals,parents,c,k):
 # Only observed parent/counterpart rows; hierarchical backoff to context column mean.
 p=np.asarray(parents);groups=max(p)+1;total=np.zeros((groups,c,k));count=np.zeros_like(total);np.add.at(total,(p[rows[:,0]],rows[:,1],rows[:,2]),vals);np.add.at(count,(p[rows[:,0]],rows[:,1],rows[:,2]),1);s=total.sum(0);n=count.sum(0);mean=np.divide(s,n,out=np.full((c,k),float(vals.mean())),where=n>0);return frozen(np.divide(total,count,out=np.broadcast_to(mean,total.shape).copy(),where=count>0)),frozen(mean)

def local_fit(f,slots,y,prior):
 A=f.V[slots];target=y-f.center[slots];return frozen(np.linalg.solve(A.T@A+RIDGE*np.eye(A.shape[1]),A.T@target+RIDGE*prior))
@dataclass(frozen=True)
class Extension:
 category:int
 parent:int
 shared:np.ndarray
 local:tuple
 choices:tuple
 widths:tuple
 source_digest:str
 def nbytes(self):return self.shared.nbytes+sum(q.nbytes for q in self.local)
@dataclass(frozen=True)
class ScopedCharts:
 n:int
 c:int
 k:int
 parent:tuple
 shared:Factor
 local:tuple
 prior:np.ndarray
 mean:np.ndarray
 choices:tuple
 widths:tuple
 witness_keys:frozenset
 extensions:tuple=()
 @classmethod
 def fit(cls,n,c,k,parent,fit,yfit,val,yval,cal,ycal,seed=0):
  p=parents_checked(parent,n);fit,yfit=check_rows(fit,yfit,n,c,k);val,yval=check_rows(val,yval,n,c,k);cal,ycal=check_rows(cal,ycal,n,c,k);disjoint(fit,val,cal)
  if len(fit)==0 or len(val)==0 or len(cal)==0:raise ValueError('missing fit/selection/calibration')
  if len(np.unique(fit[:,0]))!=n or len(np.unique(fit[:,1]))!=c:raise ValueError('unobserved category/context')
  sf=fit_factor(fit[:,[0,2]]+np.column_stack([np.zeros(len(fit),int),fit[:,1]*k]),yfit,n,c*k,seed)
  local=tuple(fit_factor(fit[fit[:,1]==j][:,[0,2]],yfit[fit[:,1]==j],n,k,seed+j+1)for j in range(c));prior,mean=fit_prior(fit,yfit,p,c,k);choices=[];widths=[]
  for j in range(c):
   v=val[val[:,1]==j];yy=yval[val[:,1]==j];q=cal[cal[:,1]==j];yc=ycal[cal[:,1]==j];base=prior[np.asarray(p)[v[:,0]],j,v[:,2]]
   cand={'shared':sf.raw(v[:,0],j*k+v[:,2]),'local':local[j].raw(v[:,0],v[:,2])};best=min(cand,key=lambda key:rmse(cand[key],yy));chosen=best if len(v)>=4 and len(q)>=4 and rmse(cand[best],yy)<=.85*rmse(base,yy)else None
   pred=sf.raw(q[:,0],j*k+q[:,2])if chosen=='shared'else local[j].raw(q[:,0],q[:,2]);choices.append(chosen);widths.append(quantile(np.abs(pred-yc))if chosen else None)
  return cls(n,c,k,p,sf,local,prior,mean,tuple(choices),tuple(widths),frozenset(map(tuple,np.concatenate([fit,val,cal]))))
 def base_digest(self):return digest(self.shared.U,self.shared.V,self.shared.center,*[q for z in self.local for q in(z.U,z.V,z.center)],self.prior,self.mean,np.asarray(self.parent),np.asarray([str(x) for x in self.choices]),np.asarray([str(x) for x in self.widths]))
 def base_nbytes(self):return self.shared.nbytes+sum(z.nbytes for z in self.local)+self.prior.nbytes+self.mean.nbytes
 def extend(self,category,parent,fit,yfit,val,yval,cal,ycal):
  if type(category)is not int or category!=self.n+len(self.extensions)or category>=MAX_CATEGORIES or type(parent)is not int or parent not in self.parent:raise ValueError('new category/observed parent identity')
  f,yf=check_rows(fit,yfit,category+1,self.c,self.k);v,yv=check_rows(val,yval,category+1,self.c,self.k);q,yq=check_rows(cal,ycal,category+1,self.c,self.k);disjoint(f,v,q)
  if any(np.any(a[:,0]!=category)for a in (f,v,q)):raise ValueError('foreign category')
  keys=frozenset(map(tuple,np.concatenate([f,v,q])))
  if keys&self.witness_keys:raise ValueError('reused evidence')
  parent_rows=np.flatnonzero(np.asarray(self.parent)==parent);sfit=np.isin(f[:,1],[i for i,x in enumerate(self.choices)if x=='shared']);sf=local_fit(self.shared,f[sfit,1]*self.k+f[sfit,2],yf[sfit],self.shared.U[parent_rows].mean(0));loc=[];choice=[];width=[]
  for j in range(self.c):
   mask=f[:,1]==j;v0=v[v[:,1]==j];yv0=yv[v[:,1]==j];q0=q[q[:,1]==j];yq0=yq[q[:,1]==j];z=local_fit(self.local[j],f[mask,2],yf[mask],self.local[j].U[parent_rows].mean(0));loc.append(z);base=self.prior[parent,j,v0[:,2]];mode=self.choices[j];factor=self.shared if mode=='shared'else self.local[j];u=sf if mode=='shared'else z;slot=v0[:,2]+(j*self.k if mode=='shared'else 0);pred=factor.center[slot]+factor.V[slot]@u
   ok=mode is not None and mask.sum()>=4 and len(v0)>=4 and len(q0)>=4 and rmse(pred,yv0)<=.85*rmse(base,yv0);slotq=q0[:,2]+(j*self.k if mode=='shared'else 0);choice.append(mode if ok else None);width.append(quantile(np.abs(factor.center[slotq]+factor.V[slotq]@u-yq0))if ok else None)
  e=Extension(category,parent,sf,tuple(loc),tuple(choice),tuple(width),digest(f,yf,v,yv,q,yq));return ScopedCharts(self.n,self.c,self.k,self.parent,self.shared,self.local,self.prior,self.mean,self.choices,self.widths,self.witness_keys|keys,self.extensions+(e,))
 def raw(self,row,mode):
  if type(row)is not tuple or len(row)!=3 or any(type(i)is not int for i in row):raise ValueError('typed diagnostic query')
  i,j,b=row
  if not(0<=i<self.n+len(self.extensions) and 0<=j<self.c and 0<=b<self.k):raise ValueError('unavailable coordinate')
  if i<self.n:
   if mode=='shared':return float(self.shared.center[j*self.k+b]+self.shared.U[i]@self.shared.V[j*self.k+b])
   if mode=='local':return float(self.local[j].center[b]+self.local[j].U[i]@self.local[j].V[b])
   if mode=='prior':return float(self.prior[self.parent[i],j,b])
  elif i<self.n+len(self.extensions):
   e=self.extensions[i-self.n]
   if mode=='shared':return float(self.shared.center[j*self.k+b]+e.shared@self.shared.V[j*self.k+b])
   if mode=='local':return float(self.local[j].center[b]+e.local[j]@self.local[j].V[b])
   if mode=='prior':return float(self.prior[e.parent,j,b])
  if mode=='mean':return float(self.mean[j,b])
  raise ValueError('unavailable coordinate')
 def predict(self,row):
  if type(row)is not tuple or len(row)!=3 or any(type(i)is not int for i in row):raise ValueError('typed query')
  i,j,b=row
  if not(0<=i<MAX_CATEGORIES and 0<=j<self.c and 0<=b<self.k):return {'status':'UNKNOWN','value':None}
  if i<self.n:mode=self.choices[j];width=self.widths[j]
  elif i<self.n+len(self.extensions):e=self.extensions[i-self.n];mode=e.choices[j];width=e.widths[j]
  else:return {'status':'UNKNOWN','value':None}
  if mode is None:return {'status':'UNKNOWN','value':None}
  return {'status':'CONDITIONAL_PREDICTION','value':self.raw(row,mode),'width':width,'mode':mode}
