"""Portable bounded source-only scalar calibration; no native authority."""
from dataclasses import dataclass
import hashlib
import numpy as np
import torch
from .codec import Binding,pack,upper_norm,valid_sha
from .bank import Bank,build_record
from .certificate import bounds
from .score import raw_sha
ALPHAS=np.array([0.,.25,.5,1.],np.float64)
CODECS=("int4","int8","fp16","fp32")
def req(v,m):
 if not v:raise ValueError(m)
@dataclass(frozen=True,slots=True)
class SourcePair:
 binding:Binding
 target:int
 prior:np.ndarray
 current:np.ndarray
def prepare(W,pairs):
 req(isinstance(W,np.ndarray)and W.ndim==2 and W.dtype==np.float32 and W.shape[0]==516 and 2<=W.shape[1]<=65536,"bounded full FP32 source projector")
 P=tuple(pairs);n=len(P)
 req(0<n<=4096 and all(type(p)is SourcePair for p in P)and len({p.binding.row for p in P})==len({p.binding.source for p in P})==n,"unique bounded source pairs")
 for p in P:
  p.binding.validate()
  req(type(p.target)is int and 0<=p.target<W.shape[1],"acquired source target")
  req(p.prior.shape==p.current.shape==(516,)and p.prior.dtype==p.current.dtype==np.float32 and np.isfinite(p.prior).all()and np.isfinite(p.current).all(),"actual finite FP32 source pair")
  req(hashlib.sha256(p.current.tobytes()).hexdigest()==p.binding.source_digest,"current source feature digest mismatch")
 Y=np.stack([p.current.astype(np.float64)for p in P]);X=np.stack([p.prior.astype(np.float64)for p in P]);y=np.array([p.target for p in P],np.int64)
 return P,Y,X-Y,y
def tile_margins(W,Y,D,y,*,block=1024,direct=False):
 n,d=Y.shape;V=W.shape[1];req(type(block)is int and 1<=block<=8192,"bounded projector tile")
 T=np.full((4,n),np.nan);R=np.full((4,n),-np.inf);max_norm=0.
 for lo in range(0,V,block):
  hi=min(V,lo+block);M=W[:,lo:hi].astype(np.float64);req(np.isfinite(M).all(),"finite source projector tile")
  max_norm=max(max_norm,float(np.max(upper_norm(M,axis=0))))
  if not direct:S=Y@M;E=D@M
  rows=np.flatnonzero((y>=lo)&(y<hi));local=y[rows]-lo
  for i,a in enumerate(ALPHAS):
   val=(Y+a*D)@M if direct else S+a*E
   T[i,rows]=val[rows,local];val[rows,local]=-np.inf;R[i]=np.maximum(R[i],val.max(1))
 req(np.isfinite(T).all()and np.isfinite(R).all(),"complete target and all rival coverage")
 return T-R,max_norm
def calibrate(W,pairs,*,block=1024,direct=False):
 P,Y,D,y=prepare(W,pairs);m,wmax=tile_margins(W,Y,D,y,block=block,direct=direct)
 # Conservative FP64 multiply/add perturbation and choice fallback for close grid ties.
 n=len(P);idx=np.arange(n);order=np.argsort(m,axis=0,kind="stable");best=m.argmax(0)
 eps=np.finfo(np.float64).eps;err=(32*516*eps/(1-516*eps))*wmax*(upper_norm(Y,axis=1)+upper_norm(D,axis=1))+1e-12
 uncertain=((m[order[-1],idx]-m[order[-2],idx])<=2*err)| (np.abs((m[best,idx]-m[0])-1e-4)<=2*err)
 uncertain &= np.any(D!=0,axis=1)
 if not direct and uncertain.any():
  m[:,uncertain]=tile_margins(W,Y[uncertain],D[uncertain],y[uncertain],block=4096,direct=True)[0]
 best=m.argmax(0);best=np.where(m[best,idx]>m[0]+1e-4,best,0)
 correction=(ALPHAS[best,None]*D).astype(np.float32)
 req(np.all(np.linalg.norm(correction.astype(np.float64),axis=1)<=np.linalg.norm(D,axis=1)+1e-6),"bounded represented calibration")
 return correction,ALPHAS[best].copy(),m,int(uncertain.sum())if not direct else 0
def calibrate_bank(owner,W,revision,epochs,pairs,*,block=1024):
 req(torch.is_tensor(W)and W.dtype==torch.float32 and W.device.type=="cpu"and W.is_contiguous()and not W.requires_grad and valid_sha(revision)and raw_sha(W)==revision,"actual bound CPU FP32 projector")
 P=tuple(pairs);stamp=(id(W),W._version,W.data_ptr());correction,alpha,m,uncertain=calibrate(W.detach().numpy(),P,block=block)
 wn=np.empty(W.shape[1],np.float64)
 for lo in range(0,W.shape[1],4096):wn[lo:lo+4096]=upper_norm(W.detach().numpy()[:,lo:lo+4096].astype(np.float64),axis=0)
 entries=[];report=[]
 for i,p in enumerate(P):
  q=correction[i]
  if not np.count_nonzero(q):
   r=build_record(p.binding,q,"fp32");mode="signed_zero";cert=True
  else:
   v=torch.from_numpy(p.current.copy())
   for mode in CODECS:
    e=pack(p.binding,q,mode);d=e.decode();z=v+torch.from_numpy(d.copy());s=(z@W).detach().numpy()
    cert=bounds(p.current,d,e.error_bound,z.numpy(),s,W.detach().numpy(),wn,limit=0)["global_cert"]
    if cert or mode==CODECS[-1]:break
   r=build_record(p.binding,q,mode);req(r.packed==e,"same source-only packed choice")
  entries.append(r);report.append(dict(source=p.binding.source,row=p.binding.row,alpha=float(alpha[i]),margins=m[:,i].tolist(),delta_sha=r.original_sha,mode=mode,source_certified=bool(cert)))
 req(stamp==(id(W),W._version,W.data_ptr())and raw_sha(W)==revision,"projector changed during source calibration")
 return Bank(owner,revision,epochs,entries),report,uncertain
