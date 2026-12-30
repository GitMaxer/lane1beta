"""Conservative incremental column norm envelope for verified rank-one writes."""
import numpy as np
from numerical import U,U64,upper_norm,req
def exact_norms(W):
 W=np.asarray(W);req(W.ndim==2 and W.dtype==np.float32,"actual represented W")
 v=np.empty(W.shape[1],np.float64)
 for lo in range(0,W.shape[1],4096):
  a=W[:,lo:lo+4096].astype(np.float64);req(np.isfinite(a).all(),"finite W");v[lo:lo+4096]=upper_norm(a,axis=0)
 return v
def terms(wn,z,e,g):
 wn=np.asarray(wn,np.float64);z=np.asarray(z);e=np.asarray(e)
 req(wn.shape==e.shape and z.dtype==e.dtype==np.float32 and 1<=len(z)<=4096 and 1<=len(e)<=65536 and np.isfinite(wn).all()and np.all(wn>=0)and np.isfinite(z).all()and np.isfinite(e).all()and np.isfinite(g)and 0<g<1e6,"finite bounded observed update")
 zn=float(upper_norm(z.astype(np.float64)));d=len(z);update=abs(g)*zn*np.abs(e.astype(np.float64))
 req(np.max(wn+update)<np.finfo(np.float32).max/8,"conservative finite range")
 under=8*(1+abs(g))*float(np.finfo(np.float32).tiny)*np.sqrt(d);gamma4=4*U/(1-4*U)
 werr=U*wn+gamma4*update+under
 return d,update,werr
def advance(wn,z,e,g):
 d,update,werr=terms(wn,z,e,g)
 return np.nextafter((wn+update+werr)*(1.+16*U64),np.inf)
def tracked_errors(wn,z,e,g,Q):
 d,update,werr=terms(wn,z,e,g);qn=upper_norm(np.asarray(Q,np.float64),axis=1)
 a64=32*d*U64/(1-d*U64)*(wn+update+werr)
 return qn[:,None]*(werr+a64)[None,:]+1e-12
