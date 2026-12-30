"""Experimental explicit source-only alternative; never an implicit default."""
import hashlib
import numpy as np
import torch
from qualified_read.calibration import prepare,calibrate,tile_margins,ALPHAS,CODECS
from qualified_read import Bank,build_record
from qualified_read.codec import pack,upper_norm,valid_sha
from qualified_read.certificate import summary_bounds
from qualified_read.score import raw_sha,stamp

BLOCKS=((0,128),(128,384),(384,512),(512,516))
def req(v,m):
 if not v:raise ValueError(m)
def family_choice(baseline,alpha,alternatives):
 """Pick source-only materially better family in fixed order; original ties retained."""
 best=float(baseline);coef=np.full(4,alpha);family="original"
 for name,pattern,m in alternatives:
  for a,v in zip(ALPHAS,m):
   if float(v)>best+1e-4:best=float(v);coef=np.asarray(pattern,np.float64)*a;family=name
 return coef,family,best
def calibrate_transition(W,pairs):
 req(torch.is_tensor(W)and W.ndim==2 and W.dtype==torch.float32 and W.device.type=="cpu"and W.is_contiguous()and not W.requires_grad,"bounded native CPU FP32 projector")
 P,Y,D,y=prepare(W.detach().numpy(),pairs);old,alpha,m,_=calibrate(W.numpy(),P)
 candidates=[]
 for name,pattern in (("transition",np.array([0.,1.,0.,0.])),("transition_rate",np.array([0.,1.,0.,1.]))):
  E=D.copy()
  for a,(l,h)in zip(pattern,BLOCKS):E[:,l:h]*=a
  margins,_=tile_margins(W.numpy(),Y,E,y,block=1024,direct=True);candidates.append((name,pattern,margins))
 result=[];reports=[]
 for i,p in enumerate(P):
  j=int(np.flatnonzero(ALPHAS==alpha[i])[0]);coef,family,best=family_choice(m[j,i],alpha[i],[(n,v,x[:,i])for n,v,x in candidates])
  d=D[i].copy()
  for a,(l,h)in zip(coef,BLOCKS):d[l:h]*=a
  d=d.astype(np.float32)
  req(np.linalg.norm(d.astype(np.float64))<=np.linalg.norm(D[i])+1e-6,"bounded source drift")
  base=torch.from_numpy(p.current.copy())
  def represented(z):
   v=(base+torch.from_numpy(z))@W;t=float(v[p.target]);v[p.target]=-torch.inf;return t-float(v.max())
  m0=represented(old[i]);m1=represented(d)
  if m1<m0:coef=np.full(4,alpha[i]);family="original";d=old[i].copy();m1=m0
  result.append(d);reports.append(dict(source=p.binding.source,row=p.binding.row,alpha=coef.tolist(),family=family,baseline_margin=m0,source_margin=m1,delta_sha=hashlib.sha256(d.tobytes()).hexdigest()))
 return np.stack(result),reports
def calibrate_transition_bank(owner,W,revision,epochs,pairs):
 req(torch.is_tensor(W)and W.ndim==2 and W.shape[0]==516 and 2<=W.shape[1]<=65536 and W.dtype==torch.float32 and W.device.type=="cpu"and W.is_contiguous()and not W.requires_grad,"bounded native CPU FP32 projector")
 req(owner is not None and valid_sha(revision)and raw_sha(W)==revision,"actual bound CPU FP32 source revision")
 before=stamp(W);P=tuple(pairs);correction,reports=calibrate_transition(W,P);wn=np.empty(W.shape[1],np.float64)
 for lo in range(0,W.shape[1],4096):wn[lo:lo+4096]=upper_norm(W.numpy()[:,lo:lo+4096].astype(np.float64),axis=0)
 entries=[]
 for i,p in enumerate(P):
  q=correction[i]
  if not np.count_nonzero(q):record=build_record(p.binding,q,"fp32");codec="signed_zero"
  else:
   v=torch.from_numpy(p.current.copy())
   for mode in CODECS:
    e=pack(p.binding,q,mode);d=e.decode();z=v+torch.from_numpy(d.copy());s=(z@W).numpy()
    if summary_bounds(v.numpy(),d,e.error_bound,z.numpy(),s,W.numpy(),wn,limit=0)["global_cert"]or mode==CODECS[-1]:break
   record=build_record(p.binding,q,mode);req(record.packed==e,"source-only packed choice");codec=mode
  entries.append(record);reports[i]["codec"]=codec
 req(stamp(W)==before and raw_sha(W)==revision,"projector changed during source calibration")
 return Bank(owner,revision,epochs,entries),reports
