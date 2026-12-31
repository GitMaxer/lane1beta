"""M124 self-supervised paired-window physical embedding.

No action labels. Same recording provides positive pair; recording
source group is used only to remove group-specific nuisance offsets
during FIT (never to identify a participant or as inference input).
Regularized whitened symmetric cross-covariance yields orthonormal
stable directions. Cluster resolution selected by independent paired
CAL excess mutual information over within-source mismatched recordings.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PairEmbedding:
    center:np.ndarray
    scale:np.ndarray
    directions:np.ndarray
    eigenvalues:np.ndarray
    def transform(self,x,d=None):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=len(self.center) or not np.isfinite(a).all():raise ValueError('finite observed physical rows')
        return ((a-self.center)/self.scale)@self.directions[:,:d]

def _check(x,y,groups):
    x,y=np.asarray(x,float),np.asarray(y,float);g=np.asarray(groups)
    if x.ndim!=2 or y.shape!=x.shape or g.shape!=(len(x),) or len(x)<8 or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('finite paired FIT rows')
    return x,y,g

def mismatch(g,seed):
    """Deterministic no-fixed-point within-source pairing; no category IDs."""
    g=np.asarray(g);r=np.random.default_rng(seed);p=np.arange(len(g))
    for k in np.unique(g):
        ix=np.flatnonzero(g==k)
        if len(ix)<2:raise ValueError('independent source recordings needed')
        order=r.permutation(ix);p[order]=np.roll(order,1)
    return p

def fit_embedding(x,y,groups,mode='within',*,ridge=.05,seed=124):
    x,y,g=_check(x,y,groups);allx=np.concatenate((x,y));center=allx.mean(0);sd=allx.std(0);scale=np.maximum(sd,max(1e-8,float(np.median(sd))*1e-3))
    a=(x-center)/scale;b=(y-center)/scale
    if mode=='sham':b=b[mismatch(g,seed)]
    if mode in ('within','sham'):
        # Remove nuisance means only for fitting the stable subspace.
        # Held transformation uses population center, no group identity.
        a=a.copy();b=b.copy()
        for k in np.unique(g):
            ix=np.flatnonzero(g==k);mu=(a[ix].mean(0)+b[ix].mean(0))*.5;a[ix]-=mu;b[ix]-=mu
    cov=(a.T@a+b.T@b)/(2*len(a));eig,q=np.linalg.eigh(cov)
    if mode=='pca':
        ix=np.argsort(eig)[::-1];return PairEmbedding(center,scale,q[:,ix],eig[ix])
    if mode not in ('pair','within','sham'):raise ValueError('defined paired fit')
    w=(q*(1./np.sqrt(np.maximum(eig,0)+ridge)).reshape(1,-1))@q.T
    cross=(a.T@b+b.T@a)/(2*len(a));s,v=np.linalg.eigh(w@cross@w);ix=np.argsort(s)[::-1]
    return PairEmbedding(center,scale,w@v[:,ix],s[ix])

def mutual_information(a,b,k):
    z=np.zeros((k,k),float);np.add.at(z,(a,b),1.);z/=z.sum()
    prod=z.sum(1)[:,None]*z.sum(0)[None,:];nz=z>0
    return float(np.sum(z[nz]*np.log(z[nz]/prod[nz])))

def kmeans(x,k,seed):
    # Fast algebraic distance used only for experimental model selection,
    # not a strict source receipt. Same seed, four deterministic restarts.
    rng=np.random.default_rng(seed);best=None
    for _ in range(4):
        c=x[rng.choice(len(x),size=k,replace=False)].copy()
        for j in range(40):
            lab=nearest(x,c)
            n=np.bincount(lab,minlength=k)
            if np.any(n==0):
                for i in np.flatnonzero(n==0):c[i]=x[int(rng.integers(len(x)))]
                continue
            new=np.stack([x[lab==i].mean(0) for i in range(k)])
            if np.max(abs(new-c))<1e-8:c=new;break
            c=new
        loss=float(np.sum((x-c[nearest(x,c)])**2))
        if best is None or loss<best[0]:best=(loss,c.copy())
    return best[1]

def nearest(x,c):
    return np.argmin(np.sum(x*x,axis=1)[:,None]+np.sum(c*c,axis=1)[None,:]-2*x@c.T,axis=1)

def choose_clusters(model,xf,yf,xc,yc,gc,seed,*,dims=(4,8,16,32),ks=(2,3,4,6,8,12,16,24)):
    ps=[mismatch(gc,seed+100+i) for i in range(4)];best=None
    for d in dims:
        a=model.transform(xf,d);b=model.transform(yf,d);u=model.transform(xc,d);v=model.transform(yc,d)
        for k in ks:
            cc=kmeans(np.concatenate((a,b)),k,seed+31*d+k);fit=nearest(np.concatenate((a,b)),cc)
            if np.min(np.bincount(fit,minlength=k))<3:continue
            l=nearest(u,cc);r=nearest(v,cc)
            if len(np.unique(l))<k or len(np.unique(r))<k:continue
            mi=mutual_information(l,r,k);null=float(np.mean([mutual_information(l,r[p],k) for p in ps]));score=mi-null-.02*k
            if best is None or score>best[0]:best=(score,d,k,cc,mi,null)
    if best is None:raise ValueError('no supported paired cluster model')
    return best
