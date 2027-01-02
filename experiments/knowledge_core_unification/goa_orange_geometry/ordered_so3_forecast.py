"""Prefix-only observational direction forecast with bounded Lie operators.

No future sample/label as input, no physical pose or causal/native claim.
Nonlinear least squares is an optional detached SciPy research dependency.
"""
from dataclasses import dataclass
import hashlib,time
import numpy as np
from .ordered_so3_geometry import CUT,apply_rotvec,proper_kabsch,minimal_rotvec

FORECAST_MODES=('ordered_lie','abelian_lie','euclidean_additive','affine_raw','affine_lie_features','direct_procrustes')
FORECAST_CONTROLS=tuple(m for m in FORECAST_MODES if m!='ordered_lie')
FORECAST_RIDGES=(.01,.1,1.,10.)
FORECAST_RESERVED_BYTES=32*8
SIZES={'ordered_lie':24,'abelian_lie':24,'euclidean_additive':21,'affine_raw':30,'affine_lie_features':30,'direct_procrustes':9}


def _inputs(v,logs):
    a=np.asarray(v,dtype=np.float64);u=np.asarray(logs,dtype=np.float64)
    if a.ndim!=3 or a.shape[1:]!=(3,3) or not len(a) or u.shape!=(len(a),2,3) or not np.isfinite(a).all() or not np.isfinite(u).all() or not np.allclose(np.linalg.norm(a,axis=2),1.,atol=2e-8,rtol=0) or np.any(np.linalg.norm(u,axis=2)>=np.pi-CUT):raise ValueError('invalid prefix-only unit directions/logs')
    return a,u


def _bounded(raw):
    a=np.asarray(raw,dtype=np.float64);radius=np.linalg.norm(a,axis=-1,keepdims=True);limit=np.pi-CUT;ratio=np.divide(limit*np.tanh(radius/limit),radius,out=np.ones_like(radius),where=radius>0);return a*ratio


def _lie_apply(mode,state,v,u,reverse=False):
    p=state.reshape(2,3,4);features=np.concatenate([u,np.ones((*u.shape[:2],1))],axis=2);w=_bounded(np.einsum('tij,ntj->nti',p,features));w1=w[:,0];w2=w[:,1]
    if mode=='abelian_lie':return apply_rotvec(w1+w2,v[:,0])
    if reverse:return apply_rotvec(w1,apply_rotvec(w2,v[:,0]))
    return apply_rotvec(w2,apply_rotvec(w1,v[:,0]))


def _design(mode,v,u):
    n=len(v);ones=np.ones((n,1))
    if mode=='euclidean_additive':return np.c_[v[:,1]-v[:,0],v[:,2]-v[:,1],ones]
    if mode=='affine_raw':return np.c_[v.reshape(n,9),ones]
    if mode=='affine_lie_features':return np.c_[v[:,0],u.reshape(n,6),ones]
    raise ValueError('invalid Euclidean prefix design')


def _normalize_prediction(p,fallback):
    a=np.asarray(p,dtype=np.float64);norm=np.linalg.norm(a,axis=1,keepdims=True);bad=norm[:,0]<1e-8
    if not np.isfinite(a).all():raise ValueError('nonfinite forecast')
    out=np.divide(a,norm,out=np.zeros_like(a),where=norm>1e-8);out[bad]=fallback[bad];return out,int(bad.sum())


@dataclass(frozen=True,eq=False)
class DirectionForecast:
    mode:str
    state:np.ndarray
    ridge:float
    fit_digest:str

    def __post_init__(self):
        a=np.asarray(self.state,dtype=np.float64)
        if self.mode not in SIZES or self.ridge not in FORECAST_RIDGES or a.shape!=(SIZES[self.mode],) or not np.isfinite(a).all() or np.max(np.abs(a))>1e5 or not isinstance(self.fit_digest,str) or len(self.fit_digest)!=64 or any(c not in '0123456789abcdef' for c in self.fit_digest):raise ValueError('invalid fitted prefix model')
        if self.mode=='direct_procrustes':
            r=a.reshape(3,3)
            if not np.allclose(r.T@r,np.eye(3),atol=2e-8,rtol=0) or np.linalg.det(r)<0:raise ValueError('invalid proper Procrustes model')
        object.__setattr__(self,'state',np.frombuffer(a.tobytes(),dtype=np.float64))

    @property
    def active_numeric_bytes(self):return self.state.nbytes
    @property
    def reserved_numeric_bytes(self):return FORECAST_RESERVED_BYTES
    @property
    def digest(self):
        h=hashlib.sha256(b'GEO15:prefix-forecast:v1\0'+f'{self.mode}:{self.ridge}:{self.fit_digest}'.encode());h.update(np.asarray(self.state,dtype='<f8').tobytes());return h.hexdigest()

    def predict(self,v,logs,*,reverse=False):
        a,u=_inputs(v,logs)
        if self.mode in ('ordered_lie','abelian_lie'):
            if reverse and self.mode!='ordered_lie':raise ValueError('reverse diagnostic only on ordered model')
            p=_lie_apply(self.mode,self.state,a,u,reverse)
            if not np.allclose(np.linalg.norm(p,axis=1),1.,atol=2e-8,rtol=0):raise AssertionError('bounded rotor changed norm')
            return p,0
        if reverse:raise ValueError('invalid reverse forecast')
        if self.mode=='direct_procrustes':return a[:,2]@self.state.reshape(3,3).T,0
        x=_design(self.mode,a,u);p=x@self.state.reshape(-1,3)
        if self.mode=='euclidean_additive':p+=a[:,0]
        return _normalize_prediction(p,a[:,2])


def fit_forecast(v,logs,target,mode,ridge,fit_digest):
    a,u=_inputs(v,logs);y=np.asarray(target,dtype=np.float64)
    if y.shape!=(len(a),3) or not np.isfinite(y).all() or not np.allclose(np.linalg.norm(y,axis=1),1.,atol=2e-8,rtol=0) or mode not in FORECAST_MODES or ridge not in FORECAST_RIDGES:raise ValueError('invalid FIT-only target inventory')
    t=time.perf_counter();status={}
    if mode in ('ordered_lie','abelian_lie'):
        try:from scipy.optimize import least_squares
        except ImportError as ex:raise RuntimeError('GEO15 detached Lie forecast requires scipy') from ex
        init=np.zeros((2,3,4));init[:,:,:3]=np.eye(3);prior=init.ravel();n_calls=0
        def residual(p):
            nonlocal n_calls
            n_calls+=1;pred=_lie_apply(mode,p,a,u);return np.r_[(pred-y).ravel(),np.sqrt(ridge)*(p-prior)]
        result=least_squares(residual,prior,method='trf',max_nfev=100,ftol=1e-8,xtol=1e-8,gtol=1e-8);state=result.x;status=dict(converged=bool(result.success),nfev=int(result.nfev),actual_residual_calls=n_calls,status=int(result.status),fit_cost=float(result.cost))
    elif mode=='direct_procrustes':
        state=proper_kabsch(a[:,2],y,ridge)[0].ravel();status=dict(converged=True,nfev=1,actual_residual_calls=0)
    else:
        x=_design(mode,a,u);prior=np.zeros((x.shape[1],3));targ=y
        if mode=='euclidean_additive':prior[:3]=np.eye(3);prior[3:6]=np.eye(3);targ=y-a[:,0]
        elif mode=='affine_raw':prior[6:9]=np.eye(3)
        else:prior[:3]=np.eye(3)
        w=np.linalg.solve(x.T@x+ridge*np.eye(x.shape[1]),x.T@targ+ridge*prior);state=w.ravel();status=dict(converged=True,nfev=1,actual_residual_calls=0)
    return DirectionForecast(mode,state,ridge,fit_digest),dict(**status,fit_ms=1000*(time.perf_counter()-t))


def prefix_logs(v):
    a=np.asarray(v,dtype=np.float64)
    if a.shape!=(3,3):raise ValueError('three explicit prefix directions required')
    return np.stack([minimal_rotvec(a[0],a[1]),minimal_rotvec(a[1],a[2])])
