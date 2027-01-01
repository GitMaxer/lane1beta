"""Research-only feasible local trust direction with dual objective bound.
Finite precision numerical certificate; not formal runtime/stability proof.
"""
import numpy as np
def normalized(X,lo,hi):
 X=np.asarray(X,np.float64);lo=np.asarray(lo,np.float64);hi=np.asarray(hi,np.float64)
 if X.ndim!=2 or len(X)>128 or lo.shape!=(len(X),)or hi.shape!=(len(X),)or not np.isfinite(X).all()or np.isnan(lo).any()or np.isnan(hi).any()or (lo>0).any()or (hi<0).any():raise ValueError("bounded origin-feasible slabs")
 n=np.linalg.norm(X,axis=1);keep=(n>1e-14)&(np.isfinite(lo)|np.isfinite(hi));return X[keep]/n[keep,None],lo[keep]/n[keep],hi[keep]/n[keep]
def projection(u,A,l,h):
 z=u.copy();p=np.zeros(len(A));dot=A@u;active=(dot<l)|(dot>h);converged=True
 if active.any():
  converged=False
  for i in range(128):
   old=z.copy()
   for j,q in enumerate(A):
    v=z+p[j]*q;s=float(q@v);t=float(np.clip(s,l[j],h[j]));z=v+(t-s)*q;p[j]=s-t
   v=A@z
   if np.linalg.norm(z-old)<1e-10 and np.all(v>=l-1e-10)and np.all(v<=h+1e-10):converged=True;break
 v=A@z;fallback=not converged or not np.all(v>=l-1e-10)or not np.all(v<=h+1e-10)or np.linalg.norm(z)>np.linalg.norm(u)+1e-8
 if fallback:
  neg=dot<l;pos=dot>h;alpha=1.
  if neg.any():alpha=min(alpha,float(np.min(l[neg]/dot[neg])))
  if pos.any():alpha=min(alpha,float(np.min(h[pos]/dot[pos])))
  z=u*max(0.,alpha)
 return z,p,bool(fallback)
def dual_upper(x,A,l,h,p,R,s):
 # A z<=h and -A z<=-l. The signed Dykstra correction
 # supplies nonnegative upper and lower multipliers after division by s.
 # Any finite valid multipliers bound the optimum, even if not converged.
 up=np.maximum(p/s,0.);down=np.maximum(-p/s,0.)
 up[~np.isfinite(h)]=0.;down[~np.isfinite(l)]=0.
 shift=A.T@(up-down);cost=float(up[np.isfinite(h)]@h[np.isfinite(h)]-down[np.isfinite(l)]@l[np.isfinite(l)])
 val=R*float(np.linalg.norm(x-shift))+cost
 pad=1e-9*max(1.,R*R,abs(cost),R*float(np.linalg.norm(x-shift)))
 return val+pad
def choose(x,X,lo,hi,tolerance=1e-4):
 x=np.asarray(x,np.float64);X=np.asarray(X,np.float64);lo=np.asarray(lo,np.float64);hi=np.asarray(hi,np.float64)
 if x.ndim!=1 or X.ndim!=2 or X.shape[1]!=len(x)or not np.isfinite(x).all()or not 0<tolerance<=.001:raise ValueError("bounded actual local direction")
 A,l,h=normalized(X,lo,hi);R=float(np.linalg.norm(x))
 if R<=1e-14:return x.copy(),dict(lower=0.,upper=0.,relative_gap=0.,evaluations=0,stopped_by_gap=True,fallbacks=0)
 best=np.zeros_like(x);lower=0.;upper=R*R+1e-9*max(1.,R*R);count=fallbacks=0
 def test(s):
  nonlocal best,lower,upper,count,fallbacks
  z,p,fb=projection(s*x,A,l,h);count+=1;fallbacks+=int(fb);n=float(np.linalg.norm(z));within=n<=R+1e-10
  if not within:z=z*(R/n)
  a=A@z;d=float(x@z)
  if np.all(a>=l-1e-8)and np.all(a<=h+1e-8)and np.linalg.norm(z)<=R+1e-8 and d>lower:best=z.copy();lower=d
  new=dual_upper(x,A,l,h,p,R,s)
  if new>=lower-1e-8:upper=min(upper,max(new,lower))
  return within
 def done():return (upper-lower)<=tolerance*max(R*R,1e-30)
 a=1.;b=2.;test(a)
 while not done() and b<=64:
  if not test(b):break
  a=b;b*=2.
 if not done() and b<=64 and a<b:
  for _ in range(18):
   m=(a+b)/2
   if test(m):a=m
   else:b=m
   if done():break
 v=X@best;assert np.all(v>=lo-1e-8)and np.all(v<=hi+1e-8)and np.linalg.norm(best)<=R+1e-8 and upper>=lower-1e-8
 return best,dict(lower=lower,upper=upper,relative_gap=(upper-lower)/(R*R),evaluations=count,stopped_by_gap=bool(done()),fallbacks=fallbacks,execution_permitted=False)
