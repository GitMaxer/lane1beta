"""A36 bounded unlabeled spherical prototype growth.
Old chart anchors may be frozen; new-category creation depends only on
distance and fixed capacity. A cluster ID is not a semantic label.
"""
from dataclasses import dataclass
import numpy as np


def unit(a):
    x=np.asarray(a,dtype=float);n=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all()or np.any(n<=1e-12):raise ValueError("nonzero finite geometry")
    return x/n

class AdaptiveCategories:
    def __init__(self,centers,threshold,max_categories,*,freeze_old=True,initial_sums=None):
        c=unit(centers)
        if c.ndim!=2 or len(c)==0 or not -1<=threshold<=1 or type(max_categories)is not int or len(c)>max_categories or type(freeze_old)is not bool:
            raise ValueError("bounded prototype policy")
        z=c if initial_sums is None else np.asarray(initial_sums,dtype=float)
        if z.shape!=c.shape or not np.allclose(unit(z),c,atol=1e-12,rtol=0):raise ValueError("initial sufficient statistics must match anchors")
        self.centers=c.copy();self.sums=z.copy();self.initial=c.copy();self.old=len(c);self.threshold=float(threshold);self.max=max_categories;self.freeze_old=freeze_old

    def observe(self,x):
        z=unit(x)
        if z.ndim!=1 or z.shape[0]!=self.centers.shape[1]:raise ValueError("one observation")
        s=self.centers@z;i=int(s.argmax())
        if s[i]<self.threshold:
            if len(self.centers)>=self.max:return -1
            self.centers=np.vstack((self.centers,z));self.sums=np.vstack((self.sums,z));return len(self.centers)-1
        if not self.freeze_old or i>=self.old:
            t=self.sums[i]+z
            if np.linalg.norm(t)>1e-12:self.sums[i]=t;self.centers[i]=unit(t)
        return i

    def assign(self,x):
        z=unit(x);s=z@self.centers.T
        return s.argmax(axis=-1)

    def old_unchanged(self):
        return np.array_equal(self.initial,self.centers[:self.old])
