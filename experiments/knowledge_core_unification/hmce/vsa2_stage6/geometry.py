"""Variable local tangent metric on each of the 64 typed coordinates.
Triangle vertices/axis count unchanged. Two orthonormal barycentric tangent
degrees plus a separately measured ordinal coordinate. Synthetic calibration
falsifies anisotropic regions; it is not native linguistic evidence.
"""
import numpy as np
from dataclasses import dataclass
from hashlib import sha256
T=np.array([[1/np.sqrt(2),-1/np.sqrt(2),0],[1/np.sqrt(6),1/np.sqrt(6),-2/np.sqrt(6)]])
def coords(w,level):
    w=np.asarray(w,float);level=np.asarray(level,float)
    if w.shape[-1]!=3 or not np.isfinite(w).all() or np.min(w)<0 or not np.allclose(w.sum(-1),1) or not np.isfinite(level).all() or np.min(level)<0 or np.max(level)>63:raise ValueError('known simplex/level geometry')
    return np.concatenate([w@T.T,(level/63.)[...,None]],axis=-1)
@dataclass(frozen=True)
class Local:
    means:np.ndarray
    precision:np.ndarray
    adaptive:bool
    def predict(self,x,known):
        x=np.asarray(x,float);known=np.asarray(known,bool)
        if x.shape[-2:]!=(64,3) or known.shape!=x.shape[:-1] or not np.isfinite(x[known]).all():raise ValueError('64 observed coordinate masks')
        diff=np.where(known[...,None,None],x[...,None,:]-self.means,0.)
        scores=np.einsum('...dki,dij,...dkj->...dk',diff,self.precision,diff)
        return np.where(known,np.argmin(scores,axis=-1),-1)
def fit(x,y,cal,cy,adaptive):
    if x.shape[1:]!=(64,3) or y.shape!=x.shape[:-1] or len(x)<8:raise ValueError('independent source fit')
    means=np.stack([np.stack([x[y[:,i]==s,i].mean(0) for s in (0,1)]) for i in range(64)])
    residual=x-means[np.arange(64)[None,:],y]
    cov=np.einsum('ndi,ndj->dij',residual,residual)/len(x)
    trace=np.trace(cov,axis1=1,axis2=2)/3
    iso=np.eye(3)[None]*np.ones((64,1,1))
    # Bound orientation metric; not number of vertices. Fit covariance only.
    regular=.08*trace[:,None,None]*np.eye(3)+.92*cov+1e-6*np.eye(3)
    p=np.linalg.inv(regular)*trace[:,None,None]
    if adaptive:
        q0=Local(means,iso,False).predict(cal,np.ones(cy.shape,bool));q1=Local(means,p,True).predict(cal,np.ones(cy.shape,bool))
        select=np.sum(q1==cy,axis=0)>np.sum(q0==cy,axis=0)
        p=np.where(select[:,None,None],p,iso)
    else:p=iso
    return Local(means,p,adaptive)
def run(seed):
    rng=np.random.default_rng(seed+6000)
    rotations=np.stack([np.linalg.qr(rng.normal(size=(2,2)))[0] for _ in range(64)])
    # Different physical directions and aspect ratio on every typed axis.
    # Half the axes carry narrower separating directions. Levels are separately
    # measured, not derived as an extra vertex.
    d=np.stack([r[:,0] for r in rotations]);e=np.stack([r[:,1] for r in rotations])
    def sample(n):
        y=rng.integers(0,2,size=(n,64));sign=2*y-1
        # Narrow axis carries separation; nuisance covariance rotated per type.
        narrow=rng.normal(0,.026,size=(n,64));wide=rng.normal(0,.115,size=(n,64))
        tangent=(.043*sign+narrow)[...,None]*d+wide[...,None]*e
        # Keep valid simplex observations. Scaling positivity only.
        w=1/3+tangent@T
        w=np.maximum(.005,w);w/=w.sum(-1,keepdims=True)
        level=np.clip(np.rint(31+sign*2+rng.normal(0,9,size=(n,64))),0,63)
        return coords(w,level),y
    x,y=sample(192);c,cy=sample(96);t,ty=sample(256)
    known=rng.random(ty.shape)>.25
    a=fit(x,y,c,cy,True);b=fit(x,y,c,cy,False)
    pred=a.predict(t,np.ones(ty.shape,bool));flat=b.predict(t,np.ones(ty.shape,bool));partial=a.predict(np.where(known[...,None],t,np.nan),known)
    # Equal-info flat full metric is mathematically identical; test explicitly.
    direct=np.empty_like(pred)
    for i in range(64):
        for j in range(len(t)):
            diff=t[j,i]-a.means[i]
            direct[j,i]=np.argmin([v@a.precision[i]@v for v in diff])
    assert np.array_equal(pred,direct) and np.all(partial[~known]==-1) and np.array_equal(partial[known],pred[known])
    ev=np.linalg.eigvalsh(a.precision)
    return dict(seed=seed,n=int(ty.size),adaptive_correct=int((pred==ty).sum()),isotropic_correct=int((flat==ty).sum()),
                exact_equal_info_flat=bool(np.array_equal(pred,direct)),adaptive_axes=int(np.count_nonzero(np.max(abs(a.precision-np.eye(3)),axis=(1,2))>1e-9)),
                masked_n=int(known.sum()),masked_correct=int((partial[known]==ty[known]).sum()),missing_refused=int((~known).sum()),
                max_local_metric_ratio=float(np.max(ev[:,-1]/ev[:,0])),axes=64,vertices=3,
                parameters_bytes=a.means.nbytes+a.precision.nbytes,ordinary_bytes=b.means.nbytes,
                precision_sha256=sha256(a.precision.tobytes()).hexdigest())
