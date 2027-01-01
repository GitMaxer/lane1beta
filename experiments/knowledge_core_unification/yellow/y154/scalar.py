"""Research-only scalar dose maximum for represented source margin utility."""
import math
import numpy as np
def req(v,m):
 if not v:raise ValueError(m)
def full_margin(S,B,y,a):
 v=S+a*B;i=np.arange(len(y));target=v[i,y].copy();v[i,y]=-np.inf
 return target-v.max(1)
def cap(S,B,y,base,epsilon):
 n,V=S.shape;i=np.arange(n);positive=base>0;f=np.minimum(epsilon,base[positive])
 gaps=S[i,y][positive,None]-S[positive]
 slopes=B[i,y][positive,None]-B[positive]
 allowed=slopes<0
 for j,col in enumerate(y[positive]):allowed[j,col]=False
 if not np.any(allowed):return 1.
 numer=gaps-f[:,None]
 req(np.min(numer[allowed])>=-1e-10,"origin must satisfy every current floor")
 ratio=np.min(np.maximum(numer[allowed],0.)/(-slopes[allowed]))
 return min(1.,max(0.,float(ratio)-1e-12))
def envelopes(S,B,y):
 rows=[];total=0
 for i,t in enumerate(y):
  a=S[i];b=B[i];v=a+b
  i0=int(np.argmax(np.where(np.arange(len(a))==t,-np.inf,a)));i1=int(np.argmax(np.where(np.arange(len(a))==t,-np.inf,v)))
  # Strict dominance by a single true endpoint champion at BOTH
  # endpoints implies dominance on the whole closed scalar segment.
  slack=1e-12*max(1.,float(np.max(np.abs(a))),float(np.max(np.abs(v))))
  dominated=((a<a[i0]-slack)&(v<v[i0]-slack))|((a<a[i1]-slack)&(v<v[i1]-slack))
  keep=~dominated;keep[t]=False;keep[i0]=True;keep[i1]=True
  rows.append((a[t],b[t],a[keep],b[keep]));total+=int(keep.sum())
 return rows,total
def search(S,B,y):
 S=np.asarray(S,np.float64);B=np.asarray(B,np.float64);y=np.asarray(y,dtype=np.int64)
 req(S.ndim==2 and B.shape==S.shape and y.shape==(len(S),)and S.shape[1]>=2 and np.isfinite(S).all()and np.isfinite(B).all()and np.all((0<=y)&(y<S.shape[1])),"finite actual score scalar problem")
 base=full_margin(S,B,y,0.);positive=base>0;floor=np.clip(base,0.,.05)
 env,count=envelopes(S,B,y)
 def m(a):return np.array([at+a*bt-np.max(ar+a*br)for at,bt,ar,br in env])
 def util(v):return float(-np.logaddexp(0.,-v).sum()-4*np.maximum(floor-v,0.)[positive].sum())
 u0=util(base)
 def U(a):return util(m(a))
 def best(hi):
  if hi<=0:return 0.
  x0=0.;x1=hi;g=(math.sqrt(5.)-1.)/2.;c=x1-g*(x1-x0);d=x0+g*(x1-x0);uc,ud=U(c),U(d)
  for _ in range(40):
   if uc>ud:x1,d,ud=d,c,uc;c=x1-g*(x1-x0);uc=U(c)
   else:x0,c,uc=c,d,ud;d=x0+g*(x1-x0);ud=U(d)
  return min((0.,hi,c,d,(x0+x1)/2.),key=lambda a:(-U(a),a))
 strict=cap(S,B,y,base,.05);cross=cap(S,B,y,base,.001)
 req(strict<=cross+1e-10,"nested current floor regions")
 choices={"zero":0.,"quarter":.25,"full":1.,"strict":best(strict),"positive":best(cross),"free":best(1.)}
 out={}
 for name,a in choices.items():
  ma=m(a);ref=full_margin(S,B,y,a);req(np.max(np.abs(ma-ref))<1e-10,"exact screened full rival margin")
  if name=="strict":req(np.all(ma[positive]>=floor[positive]-1e-10),"represented strict floor")
  if name=="positive":req(np.all(ma[positive]>=np.minimum(.001,base[positive])-1e-10),"represented positive guard")
  out[name]=dict(alpha=a,utility_gain=util(ma)-u0,margins=ma,positive=int((ma>0).sum()))
 for a in (.125,.5,.75,strict,cross):req(np.max(np.abs(m(a)-full_margin(S,B,y,a)))<1e-10,"full-envelope validation")
 req(out["strict"]["utility_gain"]>=-1e-10 and out["positive"]["utility_gain"]>=out["strict"]["utility_gain"]-1e-9 and out["free"]["utility_gain"]>=out["positive"]["utility_gain"]-1e-9,"nested origin-feasible utility")
 return dict(base=base,floor=floor,positive=positive,strict_cap=strict,positive_cap=cross,retained_lines=count,total_lines=len(y)*(S.shape[1]-1),choices=out)
