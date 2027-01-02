"""GEO16 explicit role-coupled positive geometric metric, readout-neutral.

Three fixed six-coordinate source roles, no graph expansion/fact authority.
Pair Laplacian terms are finite algebraic differences of supplied displacements,
not asserted physical axis alignment or causal interaction.
"""
from dataclasses import dataclass
import hashlib,time
import numpy as np

MODES=('laplacian6','diagonal6','role_psd6','product3','diagonal18','full_psd18')
PARAMS={'laplacian6':6,'diagonal6':6,'role_psd6':6,'product3':3,'diagonal18':18,'full_psd18':171}
PAIR=((0,1),(0,2),(1,2))
RIDGES=(.002,.02,.2)
MIN_EIG=.01
MAX_EIG=128.


def _rows(x):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=18 or not len(a) or not np.isfinite(a).all() or np.max(np.abs(a))>1e6:raise ValueError('invalid explicit 18D role displacement rows')
    return a


def _svec(m):
    d=m.shape[-1];i,j=np.triu_indices(d);factor=np.where(i==j,1.,np.sqrt(2.));return m[...,i,j]*factor


def _smat(v,d):
    a=np.asarray(v,dtype=np.float64);i,j=np.triu_indices(d)
    if a.shape[-1]!=len(i):raise ValueError('invalid symmetric role coefficients')
    out=np.zeros(a.shape[:-1]+(d,d));factor=np.where(i==j,1.,np.sqrt(2.));out[...,i,j]=a/factor;out[...,j,i]=a/factor;return out


def role_features(delta,mode):
    d=_rows(delta);r=d.reshape(-1,3,6);role=np.sum(r*r,axis=2)
    if mode=='product3':return role
    if mode=='diagonal6':return np.sum(r.reshape(-1,3,2,3)**2,axis=3).reshape(-1,6)
    if mode=='laplacian6':return np.c_[role,np.stack([np.sum((r[:,a]-r[:,b])**2,axis=1) for a,b in PAIR],axis=1)]
    if mode=='role_psd6':return _svec(np.einsum('nbi,nci->nbc',r,r))
    if mode=='diagonal18':return d*d
    if mode=='full_psd18':
        i,j=np.triu_indices(18);return d[:,i]*d[:,j]*np.where(i==j,1.,np.sqrt(2.))
    raise ValueError('unsupported explicit metric mode')


def _validated_batch(batch):
    a=_rows(batch.near);b=_rows(batch.far);ctx=np.asarray(batch.context);groups=tuple(batch.groups)
    if a.shape!=b.shape or ctx.shape!=(len(a),) or ctx.dtype.kind not in 'iu' or np.any(ctx<0) or np.any(ctx>=3) or len(groups)!=len(a) or not all(isinstance(g,str) and g for g in groups) or not isinstance(batch.version,str) or not batch.version:raise ValueError('invalid source-grouped paired preferences')
    return a,b,ctx,groups


def inventory_digest(batch):
    a,b,c,g=_validated_batch(batch);h=hashlib.sha256(b'GEO16:triplets:v1\0'+batch.version.encode()+b'\0')
    for v,t in ((a,'<f8'),(b,'<f8'),(c,'<i8')):h.update(str(v.shape).encode()+b'\0');h.update(np.asarray(v,dtype=t).tobytes())
    for x in g:h.update(x.encode()+b'\0')
    return h.hexdigest()


def design(batch,mode):
    a,b,_,_=_validated_batch(batch);norm=np.maximum(np.sum(a*a+b*b,axis=1),1e-12);return (role_features(b,mode)-role_features(a,mode))/norm[:,None]


def _prior(mode):
    if mode=='laplacian6':return np.r_[np.ones(3),np.zeros(3)]
    if mode=='role_psd6':return _svec(np.eye(3))
    if mode=='full_psd18':return _svec(np.eye(18))
    return np.ones(PARAMS[mode])


def _objective(z,w,prior,ridge):
    p=len(prior)
    def obj(v):
        margin=z@v;f=float(w@np.logaddexp(0.,-margin)+ridge*np.mean((v-prior)**2));prob=np.exp(-np.logaddexp(0.,margin));g=-(z.T@(w*prob))+2*ridge*(v-prior)/p;return f,g
    return obj


def _fit_positive(z,w,mode,ridge):
    try:from scipy.optimize import minimize
    except ImportError as ex:raise RuntimeError('GEO16 detached training requires scipy') from ex
    prior=_prior(mode);lo=np.r_[np.full(3,.01),np.zeros(3)] if mode=='laplacian6' else np.full(len(prior),.01);bounds=list(zip(lo,np.full(len(prior),32.)));obj=_objective(z,w,prior,ridge)
    res=minimize(obj,prior,jac=True,method='L-BFGS-B',bounds=bounds,options={'ftol':1e-12,'gtol':1e-8,'maxiter':2000});v=res.x;g=obj(v)[1];projected=v-np.clip(v-g,lo,32.)
    return v,dict(converged=bool(res.success),iterations=int(res.nit),objective=float(res.fun),projected_residual=float(np.linalg.norm(projected)),optimizer='L-BFGS-B')


def _project(v,d):
    M=_smat(v,d);e,u=np.linalg.eigh(M);e=np.clip(e,MIN_EIG,MAX_EIG);return _svec((u*e)@u.T)


def _fit_psd(z,w,mode,ridge,*,maxiter=2500,tol=2e-7):
    """Convex logistic + Frobenius ridge, PSD spectral box projection.

    Accelerated gradient with monotone restart, exact gradient in orthonormal
    symmetric-vector coordinates. Report projected-gradient residual; if cap
    reached without tolerance, do not claim exact convex optimum.
    """
    d=3 if mode=='role_psd6' else 18;prior=_prior(mode);obj=_objective(z,w,prior,ridge)
    # Global Hessian bound from logistic second derivative <=1/4.
    gram=z.T@(w[:,None]*z);L=max(.25*float(np.linalg.eigvalsh(gram)[-1])+2*ridge/len(prior),1e-10)
    x=prior.copy();y=x.copy();fx,gx=obj(x);t=1.;pg=np.inf;converged=False
    for k in range(1,maxiter+1):
        fy,gy=obj(y);v=_project(y-gy/L,d);fv,gv=obj(v)
        if fv>fx+1e-13:
            y=x.copy();t=1.;v=_project(x-gx/L,d);fv,gv=obj(v)
        # Projected stationarity in actual symmetric matrix geometry.
        if k%10==0 or k==maxiter:
            pg=float(L*np.linalg.norm(v-_project(v-gv/L,d)))
            if pg<=tol:x=v;fx=fv;gx=gv;converged=True;break
        nt=.5*(1+np.sqrt(1+4*t*t));y=v+((t-1)/nt)*(v-x);x=v;fx=fv;gx=gv;t=nt
    return x,dict(converged=converged,iterations=k,objective=fx,projected_residual=pg,optimizer='monotone projected FISTA',hessian_bound=L,gram_numeric_bytes=gram.nbytes)


@dataclass(frozen=True,eq=False)
class CrossRoleMetric:
    mode:str
    coefficients:np.ndarray
    source_version:str
    fit_digest:str
    ridge:float

    def __post_init__(self):
        a=np.asarray(self.coefficients,dtype=np.float64)
        if self.mode not in MODES or a.shape!=(3,PARAMS[self.mode]) or not np.isfinite(a).all() or not isinstance(self.source_version,str) or not self.source_version or not isinstance(self.fit_digest,str) or len(self.fit_digest)!=64 or any(c not in '0123456789abcdef' for c in self.fit_digest) or self.ridge not in RIDGES:raise ValueError('invalid source-pinned metric')
        if self.mode in ('role_psd6','full_psd18'):
            e=np.linalg.eigvalsh(_smat(a,3 if self.mode=='role_psd6' else 18))
            if np.min(e)<MIN_EIG-1e-9 or np.max(e)>MAX_EIG+1e-9:raise ValueError('metric outside positive spectral domain')
        elif self.mode=='laplacian6':
            if np.any(a[:,:3]<=0) or np.any(a[:,3:]<0) or np.any(a>32+1e-9):raise ValueError('nonpositive product or negative pair coupling')
        elif np.any(a<=0) or np.any(a>32+1e-9):raise ValueError('nonpositive diagonal metric')
        object.__setattr__(self,'coefficients',np.frombuffer(a.tobytes(),dtype=np.float64).reshape(a.shape))

    @property
    def numeric_bytes(self):return self.coefficients.nbytes

    @property
    def digest(self):
        h=hashlib.sha256(b'GEO16:metric:v1\0'+f'{self.mode}:{self.source_version}:{self.fit_digest}:{self.ridge}'.encode());h.update(np.asarray(self.coefficients,dtype='<f8').tobytes());return h.hexdigest()

    def _pin(self,version,expected_digest=None):
        if version!=self.source_version or (expected_digest is not None and expected_digest!=self.digest):raise ValueError('stale or foreign chart pin')

    def role_matrix(self,context):
        if isinstance(context,(bool,np.bool_)) or not isinstance(context,(int,np.integer)) or not 0<=context<3:raise ValueError('invalid task role')
        w=self.coefficients[int(context)]
        if self.mode=='role_psd6':return _smat(w,3)
        if self.mode=='product3':return np.diag(w)
        if self.mode=='laplacian6':
            q=np.diag(w[:3]);
            for k,(a,b) in enumerate(PAIR):q[a,a]+=w[k+3];q[b,b]+=w[k+3];q[a,b]-=w[k+3];q[b,a]-=w[k+3]
            return q
        raise ValueError('mode not uniform across role coordinates')

    def distance(self,delta,context,*,source_version,expected_digest=None):
        """Squared distance on explicit supplied displacement, not authority."""
        self._pin(source_version,expected_digest);a=_rows(delta);c=np.asarray(context)
        if c.shape==(len(a),) and c.dtype.kind in 'iu' and np.all((c>=0)&(c<3)):w=self.coefficients[c]
        else:
            c=np.asarray(c,dtype=np.float64)
            if c.shape!=(len(a),3) or not np.isfinite(c).all() or np.any(c<0) or not np.allclose(c.sum(1),1.,atol=2e-12,rtol=0):raise ValueError('pure or convex task context required')
            w=c@self.coefficients
        val=np.sum(role_features(a,self.mode)*w,axis=1)
        if not np.isfinite(val).all() or np.any(val<-1e-9):raise AssertionError('positive metric distance failed')
        return np.maximum(val,0.)

    def squared_distance(self,left,right,context,*,source_version,expected_digest=None):
        a=_rows(left);b=_rows(right)
        if a.shape!=b.shape:raise ValueError('incompatible explicit role rows')
        return self.distance(a-b,context,source_version=source_version,expected_digest=expected_digest)

    def margin(self,batch,*,expected_digest=None):
        self._pin(batch.version,expected_digest);_,_,c,_=_validated_batch(batch);z=design(batch,self.mode);return np.sum(z*self.coefficients[c],axis=1)


def fit_metric(batch,mode,ridge):
    if mode not in MODES or ridge not in RIDGES:raise ValueError('unsupported FIT mode/ridge')
    _,_,c,groups=_validated_batch(batch);g=np.asarray(groups);_,ix,count=np.unique(g,return_inverse=True,return_counts=True);weights=1./count[ix];z=design(batch,mode);out=[];status=[]
    for j in range(3):
        t=c==j;w=weights[t]
        if len(set(g[t]))<2:raise ValueError('insufficient independent source groups in task context')
        w=w/w.sum();x=z[t];start=time.perf_counter()
        v,st=_fit_psd(x,w,mode,ridge) if mode in ('role_psd6','full_psd18') else _fit_positive(x,w,mode,ridge);st.update(context=j,fit_ms=1000*(time.perf_counter()-start),fit_rows=len(x),design_numeric_bytes=x.nbytes);out.append(v);status.append(st)
    m=CrossRoleMetric(mode,np.stack(out),batch.version,inventory_digest(batch),ridge);return m,status
