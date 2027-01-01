"""A03: positive calibrated spectral weights, fixed nested bands.

Fit alters the geometric chart and its identity; it must not re-label or
silently rewrite an existing source. Strict lower anchor mass preserves
a bounded anti-alias certificate. Rotations do not mutate weights.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .geometry import Geometry, immutable
from .learned_spectrum import differences


def _simplex_floor(x, floor):
    # Euclidean projection onto sum(w)=1 and w>=floor.
    z=x-floor
    total=1-float(floor.sum())
    if total<=0:raise ValueError("invalid floor budget")
    u=np.sort(z)[::-1]
    c=np.cumsum(u)-total
    j=np.flatnonzero(u>c/np.arange(1,len(u)+1))[-1]
    return np.maximum(z-c[j]/(j+1),0)+floor


def fit_band(features,target,ridge=0.01,*,steps=700,anchor_count=5):
    x=np.asarray(features,dtype=float);y=np.asarray(target,dtype=float)
    if x.ndim!=2 or len(x)==0 or x.shape[1]!=32 or y.shape!=(len(x),) or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(abs(x)>1+1e-10) or np.any((y<0)|(y>1)):
        raise ValueError("bounded similarity observations")
    if not np.isfinite(ridge) or ridge<0 or type(steps)is not int or steps<=0 or type(anchor_count)is not int or not 0<=anchor_count<=32:
        raise ValueError("valid optimization policy")
    u=np.full(32,1/32);floor=np.full(32,1e-4);floor[:anchor_count]=.005
    A=x.T@x/len(x)+ridge*np.eye(32);b=x.T@y/len(x)+ridge*u
    L=np.linalg.eigvalsh(A)[-1]
    if L<=0:return u
    w=u.copy();z=w.copy();t=1.
    for _ in range(steps):
        ww=_simplex_floor(z-(A@z-b)/L,floor)
        tt=(1+np.sqrt(1+4*t*t))/2
        z=ww+(t-1)/tt*(ww-w);w=ww;t=tt
    return w


@dataclass(frozen=True,init=False,eq=False)
class WeightedGeometry:
    base: Geometry
    weights: np.ndarray
    id: str
    def __init__(self, base, weights):
        if type(base)is not Geometry or base.base_planes!=32 or len(base.omega)%32:
            raise ValueError("nested 32-plane geometry")
        w=np.asarray(weights,dtype=float)
        if w.shape!=(len(base.omega),) or not np.isfinite(w).all() or np.any(w<=0) or not np.allclose(w.reshape(-1,32).sum(1),1.,atol=1e-12,rtol=0):
            raise ValueError("strictly positive unit mass per band")
        object.__setattr__(self,"base",base);object.__setattr__(self,"weights",immutable(w))
        object.__setattr__(self,"id",sha256((base.id+"|weighted-v1|").encode()+self.weights.tobytes()).hexdigest())

    def encode(self,x):
        return self.base.encode(x)*np.repeat(np.sqrt(32*self.weights),2)

    def rotate(self,c,delta):
        return self.base.rotate(c,delta)

    def kernel(self,a,b):
        d=differences(a,b)
        return np.cos(d@self.base.omega.T)@self.weights/(len(self.weights)/32)

    def local_metric(self):
        return (self.base.omega.T*self.weights)@self.base.omega/(len(self.weights)/32)

    def protected_mass(self,delta):
        return float(self.weights[~self.base.support(delta)].sum()/(len(self.weights)/32))

    def lower_chord(self,x,y):
        a,b=self.base.coordinates(x),self.base.coordinates(y);d=abs(a-b)
        result=np.zeros_like(d)
        for j,axis in enumerate(self.base.axes):
            pure=(self.base.omega[:,j]!=0)&(np.count_nonzero(self.base.omega,axis=1)==1)
            w=abs(self.base.omega[pure,j]);mass=self.weights[pure]
            if axis.cyclic:
                d[...,j]=np.minimum(d[...,j],axis.span-d[...,j])
                keep=np.isclose(w,2*np.pi/axis.span,rtol=0,atol=1e-12)
            else:keep=w*axis.span<=np.pi+1e-12
            if keep.any():result[...,j]=2/np.pi*np.sqrt(np.sum(mass[keep]*w[keep]**2))*d[...,j]
        return np.linalg.norm(result,axis=-1)


def calibrate(base,fit_a,fit_b,fit_y,cal_a,cal_b,cal_y,ridges=(0.0001,0.001,0.01,0.05)):
    """Select a FIT-only candidate independently for each band using CAL.
    Uniform mass is a mandatory candidate, so bands cannot be accepted
    with worse calibration error. HELD isn't accepted by this API.
    """
    df=differences(fit_a,fit_b);dc=differences(cal_a,cal_b)
    yf=np.asarray(fit_y,dtype=float);yc=np.asarray(cal_y,dtype=float)
    if yf.shape!=(len(df),)or yc.shape!=(len(dc),)or not np.isfinite(np.r_[yf,yc]).all()or np.any((np.r_[yf,yc]<0)|(np.r_[yf,yc]>1)):
        raise ValueError("bounded observed fit/cal labels")
    ws=[];chosen=[]
    for start in range(0,len(base.omega),32):
        omega=base.omega[start:start+32];F=np.cos(df@omega.T);C=np.cos(dc@omega.T)
        u=np.full(32,1/32)
        candidates=[(float(np.mean((C@u-yc)**2)),"uniform",u)]
        for r in ridges:
            w=fit_band(F,yf,r);candidates.append((float(np.mean((C@w-yc)**2)),float(r),w))
        loss,r,w=min(candidates,key=lambda x:x[0]);ws.append(w);chosen.append((r,loss))
    return WeightedGeometry(base,np.concatenate(ws)),tuple(chosen)
