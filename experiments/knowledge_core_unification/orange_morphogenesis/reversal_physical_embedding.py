"""M136 reversal-equivariant physical transition geometry.

Measured endpoint descriptors a,b -> even=(a+b)/2, odd=b-a.
FIT paired-window stable projections separately for even and odd;
odd mean exactly zero from algebraic sign augmentation. Reversal
is reflection of odd coordinates, not an observed reversed event.
Optional paired prototype minimization enforces exact reflected
geometry using actual source rows and symmetry, no action labels.
"""
from dataclasses import dataclass,replace
import numpy as np
from .paired_physical_embedding import fit_embedding,nearest,kmeans,mutual_information,mismatch

def pair(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float);return np.concatenate(((a+b)*.5,b-a),axis=-1)

def reverse(x):
    z=np.asarray(x,float).copy()
    if z.shape[-1]%2:raise ValueError('even/odd dimension')
    z[...,z.shape[-1]//2:]*=-1
    return z

@dataclass(frozen=True)
class ParityEmbedding:
    even:object
    odd:object
    def transform(self,x,d=None):
        a=np.asarray(x,float);n=a.shape[1]//2;m=min(d//2 if d is not None else n,n)
        return np.concatenate((self.even.transform(a[:,:n],m),self.odd.transform(a[:,n:],m)),axis=1)

def fit_parity(x,y,g,seed):
    n=x.shape[1]//2;e=fit_embedding(x[:,:n],y[:,:n],g,'pair',seed=seed)
    a=x[:,n:];b=y[:,n:];o=fit_embedding(np.concatenate((a,-a)),np.concatenate((b,-b)),np.concatenate((g,g)),'pair',seed=seed)
    o=replace(o,center=np.zeros(n,float))
    return ParityEmbedding(e,o)

def paired_kmeans(x,k,seed):
    if k%2:raise ValueError('paired cluster count')
    m=k//2;rng=np.random.default_rng(seed);best=None
    for _ in range(5):
        a=x[rng.choice(len(x),m,replace=False)].copy()
        for j in range(50):
            centers=np.concatenate((a,reverse(a)));lab=nearest(x,centers);new=[]
            for i in range(m):
                rows=np.concatenate((x[lab==i],reverse(x[lab==i+m])))
                new.append(rows.mean(0) if len(rows) else x[int(rng.integers(len(x)))])
            new=np.asarray(new)
            if np.max(abs(a-new))<1e-8:a=new;break
            a=new
        centers=np.concatenate((a,reverse(a)));loss=float(np.sum((x-centers[nearest(x,centers)])**2))
        if best is None or loss<best[0]:best=(loss,centers)
    return best[1]

def choose_parity(model,xf,yf,xc,yc,gc,seed,*,paired):
    best=None;perms=[mismatch(gc,seed+20+i) for i in range(4)]
    for d in (4,8,12,16,24):
        a=model.transform(xf,d);b=model.transform(yf,d);u=model.transform(xc,d);v=model.transform(yc,d)
        for k in (4,6,8,10,12):
            xx=np.concatenate((a,b));c=paired_kmeans(xx,k,seed+d*13+k) if paired else kmeans(xx,k,seed+d*13+k)
            fit=nearest(xx,c);l=nearest(u,c);r=nearest(v,c)
            # Every represented domain independently supported by actual
            # measured FIT observations; no support from hypothetical reverse.
            if np.min(np.bincount(fit,minlength=k))<3 or len(np.unique(l))<k or len(np.unique(r))<k:continue
            mi=mutual_information(l,r,k);null=float(np.mean([mutual_information(l,r[p],k) for p in perms]));score=mi-null-.02*k
            if best is None or score>best[0]:best=(score,d,k,c,mi,null)
    return best
