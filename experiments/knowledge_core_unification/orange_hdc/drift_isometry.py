"""Detached train-paired source geometry alignment, no native state or labels."""
import numpy as np
from osc_recognition import require

def norm(x):
 a=np.asarray(x,dtype=np.float64);n=np.linalg.norm(a,axis=-1,keepdims=True);require(a.ndim>=1 and np.isfinite(a).all()and np.all(n>1e-10),'nonzero finite source features');return a/n
class Map:
 def __init__(self,z,r):
  self.z=z;self.r=r;require(np.max(abs(r.T@r-np.eye(len(r))))<1e-10 and np.max(abs(z.T@z-np.eye(len(r))))<1e-10,'exact orthogonal span transport')
 def __call__(self,x):
  a=np.asarray(x,dtype=np.float64);return a+(a@self.z@(self.r-np.eye(len(self.r))))@self.z.T
 @property
 def rank(self):return len(self.r)

def fit(current,old,regularization=0.):
 a=norm(current);b=norm(old);require(a.ndim==2 and a.shape==b.shape and len(a)>=2 and regularization>=0,'paired actual train geometry');u,s,_=np.linalg.svd(np.concatenate((a,b)).T,full_matrices=False);z=u[:,s>s[0]*1e-10];m=(a@z).T@(b@z)+regularization*np.eye(z.shape[1]);u,s,v=np.linalg.svd(m);return Map(z,u@v)

def mean_rotation(current,old):
 a=norm(norm(current).mean(0));b=norm(norm(old).mean(0));c=float(np.clip(a@b,-1,1));v=b-c*a;n=float(np.linalg.norm(v));require(n>1e-10,'nondegenerate mean plane');z=np.stack([a,v/n],axis=1);return Map(z,np.array([[c,n],[-n,c]]))
