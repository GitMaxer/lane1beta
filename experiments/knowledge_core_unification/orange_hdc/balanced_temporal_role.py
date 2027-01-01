"""Balanced one future-role sign discrepancy, fit only unlabeled native code energies."""
import numpy as np
from native_flat_scope import require
def choose(energies,seed=17301,steps=16):
    x=np.asarray(energies,dtype=np.float64)
    require(x.ndim==2 and x.shape[1]==64 and len(x)>0 and np.isfinite(x).all()and np.all(x>=0)and np.max(abs(x.sum(axis=1)-1))<1e-5,'normalized native token energy')
    rng=np.random.default_rng(seed);book=np.ones((64,256),dtype=np.float64)
    for j in range(256):book[rng.permutation(64)[:32],j]=-1
    z=x@book;mx=np.max(abs(z),axis=0);avg=np.mean(abs(z),axis=0);index=int(np.lexsort((np.arange(256),avg,mx))[0]);start=book[:,index].copy();s=start.copy();path=[]
    for _ in range(steps):
        old=x@s;baseline=(float(np.max(abs(old))),float(np.mean(abs(old))))
        plus=np.flatnonzero(s>0);minus=np.flatnonzero(s<0);a,b=np.meshgrid(plus,minus,indexing='ij');a=a.reshape(-1);b=b.reshape(-1)
        z=old[:,None]+2*(x[:,b]-x[:,a]);mx=np.max(abs(z),axis=0);avg=np.mean(abs(z),axis=0);i=int(np.lexsort((np.arange(len(a)),avg,mx))[0]);best=(float(mx[i]),float(avg[i]))
        if best>=(baseline[0]-1e-12,baseline[1]):break
        s[a[i]]=-1;s[b[i]]=1;path.append(dict(positive_to_negative=int(a[i]),negative_to_positive=int(b[i]),train_max=best[0],train_mean=best[1]))
    require(sum(s>0)==sum(s<0)==32,'exact balanced sign role')
    return start.astype(np.float32),s.astype(np.float32),path
