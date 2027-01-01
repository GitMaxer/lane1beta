"""Research-only exact full-vocabulary blockwise affine-grid margins."""
import itertools
import numpy as np
def require(v,m):
 if not v:raise ValueError(m)
def margins(W,base,components,grid,target,*,block=1024):
 W=np.asarray(W);Q=np.asarray(base,dtype=np.float64);parts=tuple(np.asarray(x,dtype=np.float64)for x in components);G=tuple(tuple(a for a in v)for v in grid);y=np.asarray(target)
 n,d=Q.shape;V=W.shape[1]if W.ndim==2 else 0
 require(W.ndim==2 and W.shape[0]==d and n>0 and d>0 and V>=2 and n<=4096 and 1<=len(parts)<=2 and all(x.shape==Q.shape for x in parts),"bounded actual calibration dimensions")
 require(type(block)is int and 1<=block<=8192 and 1<=len(G)<=64 and all(len(g)==len(parts) and np.isfinite(g).all() for g in G),"bounded grid/block")
 require(y.shape==(n,)and np.issubdtype(y.dtype,np.integer)and np.all((0<=y)&(y<V)),"valid target columns")
 require(np.isfinite(Q).all()and all(np.isfinite(x).all()for x in parts),"finite source feature")
 t=np.full((len(G),n),np.nan);r=np.full((len(G),n),-np.inf);visits=0
 for lo in range(0,V,block):
  hi=min(V,lo+block);M=W[:,lo:hi].astype(np.float64,copy=True);require(np.isfinite(M).all(),"finite projector tile")
  S=Q@M;D=[x@M for x in parts];rows=np.flatnonzero((y>=lo)&(y<hi));local=y[rows]-lo
  for i,g in enumerate(G):
   val=S.copy()
   for a,z in zip(g,D):
    if a:val+=a*z
   t[i,rows]=val[rows,local];val[rows,local]=-np.inf
   r[i]=np.maximum(r[i],val.max(axis=1))
  visits+=hi-lo
 require(visits==V and np.isfinite(t).all()and np.isfinite(r).all(),"complete represented target and rival coverage")
 return t-r

def choose(M,grid,parts,base_index=0):
 G=tuple(tuple(a for a in v)for v in grid);M=np.asarray(M,dtype=np.float64);n=M.shape[1]
 require(M.shape==(len(G),n)and G[base_index]==tuple(0. for _ in parts),"baseline grid")
 decisions=[]
 for j in range(n):
  g=min(range(len(G)),key=lambda i:(-M[i,j],np.linalg.norm(sum(a*x[j]for a,x in zip(G[i],parts))),G[i]))
  if M[g,j]<=M[base_index,j]+1e-4:g=base_index
  decisions.append(g)
 return np.array(decisions,dtype=np.int64)
