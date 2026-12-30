"""Experimental CPU FP32 scoring reuse; no native hooks or permissions."""
import math
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y159.packed_bank import upper_norm
def req(v,m):
 if not v:raise ValueError(m)
def colnorm(W):
 req(torch.is_tensor(W)and W.ndim==2 and W.dtype==torch.float32 and W.device.type=="cpu","CPU FP32 full projector")
 wn=np.empty(W.shape[1],np.float64)
 for lo in range(0,W.shape[1],4096):
  ww=W.detach().numpy()[:,lo:lo+4096].astype(np.float64);req(np.isfinite(ww).all(),"finite projector")
  wn[lo:lo+4096]=upper_norm(ww,axis=0)
 return wn
def decision(base,decoded,error,exact,W,wn,*,duplicate=False):
 req(base.dtype==decoded.dtype==W.dtype==torch.float32 and base.device.type==decoded.device.type==W.device.type=="cpu"and base.ndim==1 and decoded.shape==base.shape and W.ndim==2 and W.shape[0]==len(base) and W.shape[1]==len(wn)>=2 and type(exact)is bool and math.isfinite(error)and error>=0,"actual finite CPU FP32 scoring inputs")
 req(bool(torch.isfinite(base).all())and bool(torch.isfinite(decoded).all())and np.isfinite(wn).all() and (wn>=0).all(),"finite actual read and certified column norm")
 z=base+decoded;req(bool(torch.isfinite(z).all()),"finite candidate read")
 s=(z@W).detach();req(bool(torch.isfinite(s).all()),"finite candidate scores")
 w=int(s.argmax());scores=s.double().numpy();top=float(scores[w]);scores[w]=-np.inf;margin=top-float(scores.max())
 b0=upper_norm(base.detach().double().numpy());dq=upper_norm(decoded.detach().double().numpy());eps=np.finfo(np.float32).eps;gamma=len(base)*eps/(1.-len(base)*eps)
 radius=float((error+eps*(2*b0+2*dq+error))*(1.+2048*np.finfo(np.float64).eps))
 nz=upper_norm(z.detach().double().numpy());bound=float((radius+gamma*(2*nz+radius))*(wn[w]+wn.max())+1e-8)
 certified=margin>bound;allowed=certified or exact
 if not allowed:out=(base@W).detach();n=2;read=base
 elif duplicate:out=(z@W).detach();n=2;read=z
 else:out=s;n=1;read=z
 req(bool(torch.isfinite(out).all()),"finite selected scores")
 return read,out,dict(allowed=bool(allowed),certified=bool(certified),exact=exact,margin=margin,bound=bound,matmuls=n)
