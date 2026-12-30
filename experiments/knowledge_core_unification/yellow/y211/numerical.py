"""Conservative CPU FP32 local rank-one source score rounding envelope."""
import numpy as np
U=float(np.finfo(np.float32).eps);U64=float(np.finfo(np.float64).eps)
def req(v,m):
 if not v:raise ValueError(m)
def upper_norm(x,axis=None):
 return np.nextafter(np.linalg.norm(x,axis=axis)*(1.+2048*U64),np.inf)
def columns(W,z,e,g,Q):
 W=np.asarray(W);z=np.asarray(z);e=np.asarray(e);Q=np.asarray(Q,np.float64)
 req(W.ndim==2 and W.dtype==z.dtype==e.dtype==np.float32 and W.shape==(len(z),len(e))and Q.shape[1]==len(z)and 1<=len(z)<=4096 and 1<=len(e)<=65536 and np.isfinite(g)and g>0 and np.isfinite(z).all()and np.isfinite(e).all()and np.isfinite(Q).all(),"bounded finite CPU FP32 rank-one model")
 wn=np.empty(W.shape[1],np.float64);peak=0.
 for lo in range(0,W.shape[1],4096):
  a=W[:,lo:lo+4096].astype(np.float64);req(np.isfinite(a).all(),"finite represented W");peak=max(peak,float(np.max(np.abs(a))));wn[lo:lo+4096]=upper_norm(a,axis=0)
 req(peak+abs(g)*float(np.max(np.abs(z)))*float(np.max(np.abs(e)))<np.finfo(np.float32).max/8 and g<1e6,"conservative finite multiply/add range")
 d=len(z);zn=float(upper_norm(z.astype(np.float64)));qn=upper_norm(Q,axis=1)
 update=abs(g)*zn*np.abs(e.astype(np.float64))
 # Allow safe upper bounds even in the presence of underflow or flush-to-zero.
 tiny=float(np.finfo(np.float32).tiny)
 # Intermediate outer-product underflow is multiplied by g before the add.
 under=8*(1+abs(g))*tiny*np.sqrt(d)
 gamma4=4*U/(1-4*U)
 werr=U*wn+gamma4*update+under
 # Include both FP64 source score/matmul paths and subtraction buffer.
 a64=32*d*U64/(1-d*U64)*(wn+update+werr)
 err=qn[:,None]*(werr+a64)[None,:]+1e-12
 return err
def certify(S,D,y,floor,eligible,err,toler=3e-5):
 req(S.shape==D.shape==err.shape and y.shape==floor.shape==eligible.shape==(len(S),)and np.isfinite(S).all()and np.isfinite(D).all()and np.isfinite(err).all()and np.all(err>=0),"finite complete score bounds")
 j=np.arange(len(y));p=S+D;gaps=p[j,y][:,None]-p;bound=err[j,y][:,None]+err
 gaps[j,y]=np.inf
 low=(gaps-bound).min(1)
 return dict(strict=bool(np.all(low[eligible]>=floor[eligible])and np.all(low[eligible]>0)),tolerant=bool(np.all(low[eligible]>=floor[eligible]-toler)and np.all(low[eligible]>0)),row_lower=low,margin_error_bound=bound)
