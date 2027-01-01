"""A02: learn a conditional stationary physical metric from observed pairs.

No target names, labels, decoder, or native weights. An explicit bounded
law class: exp(-.5 d^T A d - rho(1-cos(angle))). Unknown/nonstationary
contexts can fail calibration. Sparse/local spectra are approximations.
"""
from dataclasses import dataclass
import numpy as np
from .geometry import AXES,Geometry,immutable

PAIRS=tuple((i,j)for i in range(4)for j in range(i,4))

def differences(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=5 or len(a)==0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("paired finite observed coordinates")
    for x in (a,b):
        for j,z in enumerate(AXES):
            if not z.cyclic and np.any((x[:,j]<z.low)|(x[:,j]>z.high)):raise ValueError("pair outside bounds")
    return a-b

def design(d):
    return np.column_stack([d[:,i]*d[:,j]*(1 if i==j else 2) for i,j in PAIRS]+[2*(1-np.cos(d[:,4]))])

@dataclass(frozen=True,eq=False)
class Metric:
    A: np.ndarray
    rho: float
    rank: int

    def similarity(self,a,b):
        d=differences(a,b);z=d[:,:4]
        return np.exp(-.5*np.einsum("ni,ij,nj->n",z,self.A,z)-self.rho*(1-np.cos(d[:,4])))

def fit(a,b,k):
    d=differences(a,b);v=np.asarray(k,dtype=float)
    if v.shape!=(len(d),) or not np.isfinite(v).all() or np.any((v<=0)|(v>1)):
        raise ValueError("observed similarity in (0,1]")
    X=design(d);w,_,rank,_=np.linalg.lstsq(X,-2*np.log(v),rcond=None)
    if rank!=len(PAIRS)+1:raise ValueError("unidentifiable physical law")
    A=np.zeros((4,4))
    for (i,j),c in zip(PAIRS,w):A[i,j]=A[j,i]=c
    l,u=np.linalg.eigh(A)
    if l.min() < -.1 or w[-1]<-.1:raise ValueError("observations incompatible with PSD law")
    A=(u*np.maximum(l,0))@u.T
    return Metric(immutable(A),float(max(0,w[-1])),int(rank))

def spectrum(m,seed,layout,dimension=64):
    """Fixed pure anchor rows plus sampled spectrum of learned law.
    Same payload as A01. Full learned covariance is counted separately.
    """
    if type(m)is not Metric or layout not in ("local","mixed","dense") or dimension not in (64,256,512):
        raise ValueError("known metric and layout")
    rng=np.random.default_rng(seed);rows=[]
    for band in range(dimension//64):
        for j,a in enumerate(AXES):
            r=np.zeros(5);r[j]=(2*np.pi if a.cyclic else np.pi)/a.span;rows.append(r)
        # 5 pure anchors + 27 learned rows
        local=27 if layout=="local" else 15 if layout=="mixed" else 0
        for p in range(local):
            r=np.zeros(5)
            if p%3==0:
                r[:2]=rng.multivariate_normal(np.zeros(2),m.A[:2,:2])
            elif p%3==1:
                r[2]=rng.normal(0,np.sqrt(m.A[2,2]))
            else:
                r[3]=rng.normal(0,np.sqrt(m.A[3,3]));r[4]=rng.poisson(m.rho/2)-rng.poisson(m.rho/2)
            rows.append(r)
        for _ in range(27-local):
            r=np.zeros(5);r[:4]=rng.multivariate_normal(np.zeros(4),m.A);r[4]=rng.poisson(m.rho/2)-rng.poisson(m.rho/2);rows.append(r)
    return Geometry(AXES,np.asarray(rows))

def pair_score(g,a,b):
    return g.similarity(g.encode(a),g.encode(b))
