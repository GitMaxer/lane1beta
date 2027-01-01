"""Portable bounded source-only calibration. No native/source authorization."""
from dataclasses import dataclass
import itertools
import numpy as np
from .packed_bank import Binding,PackedBank,pack,upper_norm,NORM_SAFETY
from .block_calibrate import margins,choose
A=(0.,.25,.5,1.);GRID=tuple(itertools.product(A,repeat=2));CODECS=("int4","int8","fp16","fp32")
def req(v,m):
 if not v:raise ValueError(m)
@dataclass(frozen=True)
class SourceObservation:
 binding:Binding
 context:int
 target:int
 prior:np.ndarray
 current:np.ndarray

def block_top_two(W,X,block=1024):
 W=np.asarray(W);X=np.asarray(X,dtype=np.float64);req(W.ndim==2 and X.ndim==2 and X.shape[1]==W.shape[0]and W.shape[1]>=2 and 0<len(X)<=4096 and 1<=block<=8192 and np.isfinite(X).all(),"bounded finite score query")
 n=len(X);V=W.shape[1];best=np.full((n,2),-np.inf);ids=np.full((n,2),V,np.int64);i=np.arange(n)
 for lo in range(0,V,block):
  hi=min(V,lo+block);M=W[:,lo:hi].astype(np.float64);req(np.isfinite(M).all(),"finite vocabulary tile")
  S=X@M;j=S.argmax(1);value=S[i,j].copy();S[i,j]=-np.inf
  k=S.argmax(1);second=S[i,k].copy()
  ii=np.stack((j+lo,np.where(np.isfinite(second),k+lo,V)),axis=1);vv=np.stack((value,second),axis=1)
  all_ids=np.concatenate((ids,ii),axis=1);all_best=np.concatenate((best,vv),axis=1)
  order=np.lexsort((all_ids,-all_best),axis=1)[:,:2]
  best=np.take_along_axis(all_best,order,axis=1);ids=np.take_along_axis(all_ids,order,axis=1)
 req(np.all(ids[:,0]!=ids[:,1])and np.all(ids<V)and np.isfinite(best).all(),"complete full rival top two")
 return ids[:,0],best[:,0]-best[:,1]

def decompose(D,groups):
 p=[];r=[]
 for i,d in enumerate(D):
  others=[j for j,c in enumerate(groups)if c==groups[i] and j!=i];req(bool(others),"source group has no independent observations")
  axis=np.mean(D[others],axis=0);n=np.linalg.norm(axis);axis=axis/n if n>0 else np.zeros_like(axis)
  z=float(d@axis)*axis;res=d-z;req(abs(float(z@res))<1e-10,"orthogonal bounded source coordinate")
  p.append(z);r.append(res)
 return np.stack(p),np.stack(r)

def build_source_bank(W,observations,owner,projector_sha,epochs,*,block=1024):
 W=np.asarray(W,dtype=np.float32);R=tuple(observations);n=len(R)
 req(W.ndim==2 and W.shape[0]==516 and W.shape[1]>=2 and 1<=n<=4096,"bounded actual source projector")
 req(all(type(r)is SourceObservation and type(r.context)is int and type(r.target)is int and 0<=r.target<W.shape[1]for r in R)and len({r.binding.row for r in R})==n and len({r.binding.source for r in R})==n,"unique typed source observations")
 for r in R:r.binding.validate()
 X=np.stack([np.asarray(r.prior,dtype=np.float64)for r in R]);Y=np.stack([np.asarray(r.current,dtype=np.float64)for r in R]);req(X.shape==Y.shape==(n,516)and np.isfinite(X).all()and np.isfinite(Y).all(),"finite actual source pairs")
 D=X-Y;p,r=decompose(D,[a.context for a in R]);parts=(p,r);target=np.array([a.target for a in R],np.int64)
 M=margins(W,Y,parts,GRID,target,block=block)
 selected=choose(M,GRID,parts);coeff=np.array([GRID[i]for i in selected]);delta=(coeff[:,0,None]*p+coeff[:,1,None]*r).astype(np.float32)
 req(np.all(np.linalg.norm(delta.astype(np.float64),axis=1)<=np.linalg.norm(D,axis=1)+1e-6),"bounded represented correction")
 wn=np.empty(W.shape[1],np.float64)
 for lo in range(0,W.shape[1],block):wn[lo:lo+block]=upper_norm(W[:,lo:lo+block].astype(np.float64),axis=0)
 base=Y.astype(np.float32);z0=(base+delta).astype(np.float32)
 row_entries=[];summaries=[]
 for i,s in enumerate(R):
  row_entries.append([pack(s.binding,delta[i],mode)for mode in CODECS])
 for codec in CODECS:
  j=CODECS.index(codec);entries=[v[j]for v in row_entries];q=np.stack([e.decode()for e in entries]);z=(base+q).astype(np.float32)
  winner,margin=block_top_two(W,z.astype(np.float64),block=block)
  errors=np.array([e.error_bound for e in entries]);eps=np.finfo(np.float32).eps
  err=np.nextafter((errors+eps*(2*upper_norm(base.astype(np.float64),axis=1)+upper_norm(delta.astype(np.float64),axis=1)+upper_norm(q.astype(np.float64),axis=1)))*NORM_SAFETY,np.inf)
  slack=1e-9+8*516*np.finfo(np.float64).eps*wn.max()*(np.linalg.norm(z.astype(np.float64),axis=1)+np.linalg.norm(z0.astype(np.float64),axis=1))
  bound=err*(wn[winner]+wn.max())+slack
  summaries.append(dict(certified=margin>bound,margin=margin,bound=bound,winner=winner))
 chosen=[next((j for j in range(len(CODECS))if summaries[j]["certified"][i]),len(CODECS)-1)for i in range(n)]
 entries=[row_entries[i][j]for i,j in enumerate(chosen)]
 bank=PackedBank(owner,projector_sha,epochs,entries)
 records=[]
 for i,j in enumerate(chosen):
  result=summaries[j];e=entries[i]
  records.append(dict(row=R[i].binding.row,source=R[i].binding.source,coefficients=coeff[i].tolist(),mode=e.mode,payload_sha256=__import__("hashlib").sha256(e.payload).hexdigest(),error_bound=e.error_bound,payload_bytes=e.body_bytes(),source_certified=bool(result["certified"][i]),source_margin=float(result["margin"][i]),source_bound=float(result["bound"][i]),execution_permitted=False))
 return bank,records
