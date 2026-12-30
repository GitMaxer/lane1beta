"""Bounded source-specific geodesic simplex tangent transport, geometry only."""
import math
import numpy as np
from osc_recognition import rng,require
class Atlas:
 def __init__(self,seed,d,sources,angle=.35):
  require(type(seed)is int and type(d)is int and 2<=len(sources)<=d<=4096 and len(set(sources))==len(sources)and all(type(x)is str and x for x in sources)and 0<angle<=.35,'bounded source simplex');self.sources=tuple(sorted(sources));self.d=d;self.angle=float(angle);k=len(sources);z=rng(seed,'source-simplex-tangent-v1',[d,k]).standard_normal((d,k+1 if k<d else k));q,_=np.linalg.qr(z);self.anchor=q[:,0];
  # K-1 tangent basis, exact simplex generated from orthogonal centered K coordinates.
  H=np.eye(k)-np.ones((k,k))/k;u,_,_=np.linalg.svd(H);simplex=H@u[:,:k-1]*math.sqrt(k/(k-1));self.v=simplex@q[:,1:k].T;require(np.max(abs(self.v@self.v.T-(np.eye(k)*k/(k-1)-np.ones((k,k))/(k-1))))<1e-12,'exact simplex geometry')
 def transport(self,x,source,common=False):
  a=np.asarray(x);require(a.dtype in(np.float32,np.float64)and a.shape==(self.d,)and np.isfinite(a).all()and source in self.sources,'current declared finite source geometry');n=float(np.linalg.norm(a.astype(np.float64)));require(n>1e-10,'nonzero source');u=a.astype(np.float64)/n;den=1+float(self.anchor@u);require(den>1e-4,'ambiguous near-antipode transport');v=self.v[0 if common else self.sources.index(source)];t=v-float(v@u)/den*(self.anchor+u);require(abs(t@u)<1e-10 and abs(np.linalg.norm(t)-1)<1e-10,'isometric tangent transport');return (n*(math.cos(self.angle)*u+math.sin(self.angle)*t)).astype(a.dtype)

def projected(x,source,seed,angle=.35):
 a=np.asarray(x);n=float(np.linalg.norm(a.astype(np.float64)));require(n>1e-10,'nonzero source');u=a.astype(np.float64)/n;v=rng(seed,'fixed-source-sign-tangent-v1',source).integers(0,2,len(a),dtype=np.int8).astype(np.float64)*2-1;t=v-(v@u)*u;require(np.linalg.norm(t)>1e-10,'nondegenerate tangent');return (n*(math.cos(angle)*u+math.sin(angle)*t/np.linalg.norm(t))).astype(a.dtype)
