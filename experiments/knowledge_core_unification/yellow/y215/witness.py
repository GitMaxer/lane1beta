"""Conservative affine rival pruning over bounded actual source projections."""
from dataclasses import dataclass
import numpy as np
from tracker import tracked_errors
from numerical import upper_norm
def req(v,m):
 if not v:raise ValueError(m)
@dataclass(frozen=True)
class Lines:
 p:np.ndarray
 s:np.ndarray
 radius:float
 buffer:float
 total:int
 def value(self,t):
  req(np.isfinite(t)and abs(t)<=self.radius,"candidate outside certified source interval")
  return float(np.min(self.p+self.s*t))
def prune(p,s,r):
 p=np.asarray(p,np.float64);s=np.asarray(s,np.float64)
 req(p.ndim==1 and p.shape==s.shape and 1<=len(p)<=65536 and np.isfinite(p).all()and np.isfinite(s).all()and np.isfinite(r)and r>=0,"finite bounded affine rivals")
 lo=p-r*s;hi=p+r*s
 req(np.isfinite(lo).all()and np.isfinite(hi).all(),"finite representable line endpoints")
 scale=max(1.,float(np.max(np.abs(p))),float(np.max(np.abs(r*s))))
 safety=1e-10+128*np.finfo(np.float64).eps*scale
 anchors=sorted({int(lo.argmin()),int(p.argmin()),int(hi.argmin())})
 keep=np.ones(len(p),bool)
 for j in anchors:keep&=~((lo-lo[j]>safety)&(hi-hi[j]>safety))
 keep[anchors]=True
 return Lines(np.frombuffer(p[keep].tobytes(),np.float64),np.frombuffer(s[keep].tobytes(),np.float64),float(r),safety,len(p))
@dataclass(frozen=True)
class Witness:
 rows:tuple
 Q:np.ndarray
 radius:float
 def evaluate(self,z):
  z=np.asarray(z)
  req(z.dtype==np.float32 and z.shape==(self.Q.shape[1],)and np.isfinite(z).all()and np.linalg.norm(z.astype(np.float64))<=self.radius,"finite bounded represented direction")
  t=self.Q@z.astype(np.float64);lo=[];hi=[]
  for i,(l,h)in enumerate(self.rows):
   lo.append(l.value(t[i])-l.buffer);hi.append(h.value(t[i])+h.buffer)
  return np.array(lo),np.array(hi)
def build(S,Q,y,e,g,wn,x):
 S=np.asarray(S,np.float64);Q=np.asarray(Q,np.float64);x=np.asarray(x);e=np.asarray(e);y=np.asarray(y,np.int64)
 req(x.dtype==e.dtype==np.float32 and x.shape==(Q.shape[1],)and S.shape==(len(Q),len(e))and y.shape==(len(Q),)and np.all((0<=y)&(y<len(e)))and np.isfinite(S).all()and np.isfinite(Q).all()and np.isfinite(x).all(),"actual complete source scores")
 R=float(np.linalg.norm(x.astype(np.float64)))+1e-7
 zmax=np.zeros_like(x);zmax[0]=np.nextafter(np.float32(R),np.float32(np.inf));radius=float(zmax[0]);req(radius>=R,"represented teacher upper radius")
 err=tracked_errors(wn,zmax,e,g,Q);tmax=upper_norm(Q,axis=1)*radius+1e-10
 rows=[]
 for i,j in enumerate(y):
  keep=np.arange(len(e))!=j;g0=S[i,j]-S[i,keep];c=g*(float(e[j])-e[keep].astype(np.float64));b=err[i,j]+err[i,keep]
  rows.append((prune(g0-b,c,tmax[i]),prune(g0+b,c,tmax[i])))
 return Witness(tuple(rows),np.frombuffer(Q.tobytes(),np.float64).reshape(Q.shape),radius),err
