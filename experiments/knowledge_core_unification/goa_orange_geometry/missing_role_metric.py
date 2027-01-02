"""GEO17 positive metric on two explicit observed roles; target role absent.

Pure context selects role-ID map (no cross-map mixtures). Source values are
caller supplied; predicted task preference is not an observed missing fact.
"""
from dataclasses import dataclass
import hashlib,time
import numpy as np
from .cross_role_metric import _svec,_smat,_objective,_project,RIDGES,MIN_EIG,MAX_EIG

MODES=('coupled3','diag3_shared_std','diag3_shared_mean','role_psd2','product2','diag4','diagonal12','full_psd12')
PARAMS=dict(coupled3=3,diag3_shared_std=3,diag3_shared_mean=3,role_psd2=3,product2=2,diag4=4,diagonal12=12,full_psd12=78)
ROLE_MAP=np.array([[1,2],[0,2],[0,1]],dtype=np.int64);ROLE_MAP.flags.writeable=False


def observed_roles(target):
    if isinstance(target,(bool,np.bool_)) or not isinstance(target,(int,np.integer)) or not 0<=target<3:raise ValueError('invalid withheld target role')
    return tuple(map(int,ROLE_MAP[int(target)]))


def _rows(x):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=12 or not len(a) or not np.isfinite(a).all() or np.max(np.abs(a))>1e6:raise ValueError('exactly two finite observed 6D roles required')
    return a


def _roles(context,roles,n):
    c=np.asarray(context);r=np.asarray(roles)
    if c.shape!=(n,) or c.dtype.kind not in 'iu' or np.any(c<0) or np.any(c>=3) or r.shape!=(n,2) or r.dtype.kind not in 'iu' or not np.array_equal(r,ROLE_MAP[c]):raise ValueError('withheld target role map mismatch; no mixed coordinate contexts')
    return c,r


@dataclass(frozen=True,eq=False)
class MissingBatch:
    near:np.ndarray
    far:np.ndarray
    context:np.ndarray
    roles:np.ndarray
    groups:tuple
    version:str

    def __post_init__(self):
        a=_rows(self.near);b=_rows(self.far);c,r=_roles(self.context,self.roles,len(a));g=tuple(self.groups)
        if a.shape!=b.shape or len(g)!=len(a) or not all(isinstance(v,str) and v for v in g) or not isinstance(self.version,str) or not self.version:raise ValueError('invalid explicit missing-role preference batch')
        for name,v,t in (('near',a,np.float64),('far',b,np.float64),('context',c,np.int64),('roles',r,np.int64)):
            x=np.ascontiguousarray(v,dtype=t);object.__setattr__(self,name,np.frombuffer(x.tobytes(),dtype=t).reshape(x.shape))
        object.__setattr__(self,'groups',g)

    @property
    def weights(self):
        _,ix,n=np.unique(self.groups,return_inverse=True,return_counts=True);return 1./n[ix]

    @property
    def digest(self):
        h=hashlib.sha256(b'GEO17:12D:triplets:v1\0'+self.version.encode()+b'\0')
        for a,t in ((self.near,'<f8'),(self.far,'<f8'),(self.context,'<i8'),(self.roles,'<i8')):h.update(str(a.shape).encode()+b'\0');h.update(np.asarray(a,dtype=t).tobytes())
        for g in self.groups:h.update(g.encode()+b'\0')
        return h.hexdigest()


def features(delta,mode):
    d=_rows(delta);r=d.reshape(-1,2,6);role=np.sum(r*r,axis=2);g=np.sum(r.reshape(-1,2,2,3)**2,axis=3)
    if mode=='product2':return role
    if mode=='coupled3':return np.c_[role,np.sum((r[:,0]-r[:,1])**2,axis=1)]
    if mode=='diag3_shared_std':return np.c_[g[:,:,0],g[:,:,1].sum(1)]
    if mode=='diag3_shared_mean':return np.c_[g[:,:,1],g[:,:,0].sum(1)]
    if mode=='diag4':return g.reshape(-1,4)
    if mode=='role_psd2':return _svec(np.einsum('nbi,nci->nbc',r,r))
    if mode=='diagonal12':return d*d
    if mode=='full_psd12':
        i,j=np.triu_indices(12);return d[:,i]*d[:,j]*np.where(i==j,1.,np.sqrt(2.))
    raise ValueError('unsupported missing-source metric')


def design(batch,mode):return (features(batch.far,mode)-features(batch.near,mode))/np.maximum(np.sum(batch.near**2+batch.far**2,axis=1),1e-12)[:,None]


def _prior(mode):
    if mode=='coupled3':return np.array([1.,1.,0.])
    if mode=='role_psd2':return _svec(np.eye(2))
    if mode=='full_psd12':return _svec(np.eye(12))
    return np.ones(PARAMS[mode])


def _fit_positive(z,w,mode,ridge):
    try:from scipy.optimize import minimize
    except ImportError as e:raise RuntimeError('detached missing-role fit requires scipy') from e
    prior=_prior(mode);lo=np.array([.01,.01,0.]) if mode=='coupled3' else np.full(len(prior),.01);obj=_objective(z,w,prior,ridge);res=minimize(obj,prior,jac=True,method='L-BFGS-B',bounds=list(zip(lo,np.full(len(prior),32.))),options={'ftol':1e-12,'gtol':1e-8,'maxiter':2000});v=res.x;pg=v-np.clip(v-obj(v)[1],lo,32.)
    return v,dict(converged=bool(res.success),iterations=int(res.nit),projected_residual=float(np.linalg.norm(pg)),objective=float(res.fun),optimizer='L-BFGS-B')


def _fit_psd(z,w,mode,ridge,maxiter=2500,tol=2e-7):
    d=2 if mode=='role_psd2' else 12;prior=_prior(mode);obj=_objective(z,w,prior,ridge);gram=z.T@(w[:,None]*z);L=max(.25*float(np.linalg.eigvalsh(gram)[-1])+2*ridge/len(prior),1e-10)
    x=prior.copy();y=x.copy();fx,gx=obj(x);t=1.;pg=np.inf;converged=False
    for k in range(1,maxiter+1):
        _,gy=obj(y);v=_project(y-gy/L,d);fv,gv=obj(v)
        if fv>fx+1e-13:y=x.copy();t=1.;v=_project(x-gx/L,d);fv,gv=obj(v)
        if k%10==0 or k==maxiter:
            pg=float(L*np.linalg.norm(v-_project(v-gv/L,d)))
            if pg<=tol:x=v;fx=fv;gx=gv;converged=True;break
        nt=.5*(1+np.sqrt(1+4*t*t));y=v+((t-1)/nt)*(v-x);x=v;fx=fv;gx=gv;t=nt
    return x,dict(converged=converged,iterations=k,projected_residual=pg,objective=fx,optimizer='monotone projected FISTA',gram_numeric_bytes=gram.nbytes)


@dataclass(frozen=True,eq=False)
class MissingRoleMetric:
    mode:str
    coefficients:np.ndarray
    source_version:str
    fit_digest:str
    ridge:float

    def __post_init__(self):
        a=np.asarray(self.coefficients,dtype=np.float64)
        if self.mode not in MODES or a.shape!=(3,PARAMS[self.mode]) or not np.isfinite(a).all() or not isinstance(self.source_version,str) or not self.source_version or not isinstance(self.fit_digest,str) or len(self.fit_digest)!=64 or any(c not in '0123456789abcdef' for c in self.fit_digest) or self.ridge not in RIDGES:raise ValueError('invalid missing-role metric')
        if self.mode in ('role_psd2','full_psd12'):
            e=np.linalg.eigvalsh(_smat(a,2 if self.mode=='role_psd2' else 12))
            if np.min(e)<MIN_EIG-1e-9 or np.max(e)>MAX_EIG+1e-9:raise ValueError('invalid positive spectral domain')
        elif self.mode=='coupled3':
            if np.any(a[:,:2]<=0) or np.any(a[:,2]<0) or np.any(a>32+1e-9):raise ValueError('invalid positive two-role coupling')
        elif np.any(a<=0) or np.any(a>32+1e-9):raise ValueError('invalid positive diagonal')
        object.__setattr__(self,'coefficients',np.frombuffer(a.tobytes(),dtype=np.float64).reshape(a.shape))

    @property
    def numeric_bytes(self):return self.coefficients.nbytes
    @property
    def digest(self):
        h=hashlib.sha256(f'GEO17:metric:v1:{self.mode}:{self.source_version}:{self.fit_digest}:{self.ridge}'.encode());h.update(np.asarray(self.coefficients,dtype='<f8').tobytes());return h.hexdigest()

    def distance(self,delta,context,roles,*,source_version,expected_digest=None):
        if source_version!=self.source_version or (expected_digest is not None and expected_digest!=self.digest):raise ValueError('stale or foreign chart pin')
        x=_rows(delta);c,r=_roles(context,roles,len(x));d=np.sum(features(x,self.mode)*self.coefficients[c],axis=1)
        if np.any(d<-1e-9) or not np.isfinite(d).all():raise AssertionError('positive distance failed')
        return np.maximum(d,0.)

    def squared_distance(self,left,right,context,roles,*,source_version,expected_digest=None):
        a=_rows(left);b=_rows(right)
        if a.shape!=b.shape:raise ValueError('incompatible present role vectors')
        return self.distance(a-b,context,roles,source_version=source_version,expected_digest=expected_digest)

    def margin(self,batch):
        if not isinstance(batch,MissingBatch) or batch.version!=self.source_version:raise ValueError('foreign or non-missing-role batch')
        _roles(batch.context,batch.roles,len(batch.near));return np.sum(design(batch,self.mode)*self.coefficients[batch.context],axis=1)


def fit_metric(batch,mode,ridge):
    if not isinstance(batch,MissingBatch) or mode not in MODES or ridge not in RIDGES:raise ValueError('invalid explicit FIT inventory/mode')
    z=design(batch,mode);out=[];status=[];g=np.asarray(batch.groups);ww=batch.weights
    for j in range(3):
        take=batch.context==j
        if len(set(g[take]))<2:raise ValueError('insufficient source actor groups')
        w=ww[take];w=w/w.sum();x=z[take];t=time.perf_counter();v,s=_fit_psd(x,w,mode,ridge) if mode in ('role_psd2','full_psd12') else _fit_positive(x,w,mode,ridge);s.update(context=j,fit_ms=1000*(time.perf_counter()-t),rows=len(x),design_numeric_bytes=x.nbytes);out.append(v);status.append(s)
    return MissingRoleMetric(mode,np.stack(out),batch.version,batch.digest,ridge),status


@dataclass(frozen=True,eq=False)
class FutureRoleAffine:
    """Larger label-rich forecast audit: inferred future target, not observed."""
    coefficients:np.ndarray # 3 contexts x 13 (12 input+bias) x 6 future target
    source_version:str
    fit_digest:str
    ridge:float

    def __post_init__(self):
        a=np.asarray(self.coefficients,dtype=np.float64)
        if a.shape!=(3,13,6) or not np.isfinite(a).all() or not isinstance(self.source_version,str) or not self.source_version or not isinstance(self.fit_digest,str) or len(self.fit_digest)!=64 or self.ridge not in RIDGES:raise ValueError('invalid inferred future model')
        object.__setattr__(self,'coefficients',np.frombuffer(a.tobytes(),dtype=np.float64).reshape(a.shape))

    @property
    def numeric_bytes(self):return self.coefficients.nbytes
    @property
    def digest(self):
        h=hashlib.sha256(f'GEO17:inferred-future:v1:{self.source_version}:{self.fit_digest}:{self.ridge}'.encode());h.update(np.asarray(self.coefficients,dtype='<f8').tobytes());return h.hexdigest()

    def predict(self,x,target,roles,*,source_version):
        """Return inferred standardized future target descriptor, never observed."""
        if source_version!=self.source_version or tuple(roles)!=observed_roles(target):raise ValueError('foreign/mismatched observed role map')
        a=_rows(x);return np.c_[a,np.ones(len(a))]@self.coefficients[target]

    def margin(self,batch):
        if not isinstance(batch,MissingBatch) or batch.version!=self.source_version:raise ValueError('foreign or non-missing-role preference batch')
        a=np.einsum('ni,nij->nj',batch.near,self.coefficients[batch.context,:12]);b=np.einsum('ni,nij->nj',batch.far,self.coefficients[batch.context,:12]);return (np.sum(b*b,axis=1)-np.sum(a*a,axis=1))/np.maximum(np.sum(batch.near**2+batch.far**2,axis=1),1e-12)


def fit_future_affine(views,ridge,source_version):
    if len(views)!=3 or ridge not in RIDGES:raise ValueError('three explicit FIT target contexts required')
    out=[];h=hashlib.sha256(b'GEO17:future-affine:FIT:v1\0'+source_version.encode());status=[]
    for j,v in enumerate(views):
        if v.target!=j or tuple(v.roles)!=observed_roles(j) or v.version!=source_version:raise ValueError('foreign FIT view')
        x=_rows(v.x);y=np.asarray(v.y,dtype=np.float64)
        if y.shape!=(len(x),6) or not np.isfinite(y).all():raise ValueError('invalid actual future FIT labels')
        _,ix,n=np.unique(v.actors,return_inverse=True,return_counts=True);w=1./n[ix];w=w/w.sum();a=np.c_[x,np.ones(len(x))];reg=np.diag(np.r_[np.full(12,ridge),0.]);t=time.perf_counter();coef=np.linalg.solve(a.T@(w[:,None]*a)+reg,a.T@(w[:,None]*y));out.append(coef);status.append(dict(context=j,fit_rows=len(x),fit_ms=1000*(time.perf_counter()-t)))
        h.update(v.digest.encode())
    return FutureRoleAffine(np.stack(out),source_version,h.hexdigest(),ridge),status
