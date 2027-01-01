"""Restricted TensorSketch recovery with one known operand.

TensorSketch is globally lossy. Only a declared support/subspace (or a
separately qualified sparse uniqueness class) can justify an inverse. The
structured solver uses an autocorrelation Gram matrix rather than storing
all induced columns. A numerically conservative spectral gate abstains on
singularity or unstable conditioning. No target values at acquisition.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
from hashlib import sha256
import numpy as np
from scipy.linalg import cho_solve
from .tensor_sketch import TensorSketch,_frozen,_count


def _real(a,shape,label):
    if np.iscomplexobj(a):raise ValueError(f'{label} must be real')
    v=np.asarray(a,dtype='<f8')
    if v.shape!=shape or not np.isfinite(v).all():raise ValueError(f'finite {label} shape required')
    return v

def _sha(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def _side(op,known_side):
    if not isinstance(op,TensorSketch):raise TypeError('TensorSketch required')
    if known_side=='right':return op.left_hash,op.left_sign,op.right_hash,op.right_sign
    if known_side=='left':return op.right_hash,op.right_sign,op.left_hash,op.left_sign
    raise ValueError('known side must be left or right')


@dataclass(frozen=True)
class CoordinateCertificate:
    dimension:int
    indices:tuple[int,...]
    source_tag:str
    kind:str='external_support'
    def __post_init__(self):
        if type(self.dimension)!=int or self.dimension<1 or self.kind not in ('external_support','unrestricted','inferred_support') or not isinstance(self.source_tag,str)or not self.source_tag or len(self.source_tag.encode())>256:raise ValueError('declared coordinate class required')
        ix=tuple(self.indices)
        if not ix or any(type(i)!=int for i in ix)or len(set(ix))!=len(ix)or min(ix)<0 or max(ix)>=self.dimension:raise ValueError('nonempty unique in-range support required')
        if self.kind=='unrestricted'and set(ix)!=set(range(self.dimension)):raise ValueError('unrestricted class must include all coordinates')
        object.__setattr__(self,'indices',tuple(sorted(ix)))
    @classmethod
    def full(cls,n):return cls(n,tuple(range(n)),'no supplied support','unrestricted')
    @property
    def rank(self):return len(self.indices)
    @property
    def nbytes(self):return 8*self.rank # serialized index payload, Python overhead excluded
    @property
    def norm_bounds(self):return (1.,1.)
    @property
    def fingerprint(self):return sha256(repr((self.dimension,self.indices,self.source_tag,self.kind)).encode()).hexdigest()
    def expand(self,a):
        x=np.zeros(self.dimension,dtype='<f8');x[list(self.indices)]=a;return x


@dataclass(frozen=True,eq=False)
class SubspaceCertificate:
    basis:np.ndarray
    source_tag:str
    kind:str='external_subspace'
    def __post_init__(self):
        u=np.asarray(self.basis)
        if u.ndim!=2 or not u.shape[1]or u.shape[1]>u.shape[0]or not isinstance(self.source_tag,str)or not self.source_tag or len(self.source_tag.encode())>256 or self.kind not in ('external_subspace','fit_subspace','derived_range'):
            raise ValueError('declared nonempty subspace required')
        u=_real(u,u.shape,'basis')
        if not np.allclose(u.T@u,np.eye(u.shape[1]),atol=2e-10,rtol=0):raise ValueError('orthonormal certificate basis required')
        object.__setattr__(self,'basis',_frozen(u,np.float64))
    @property
    def dimension(self):return self.basis.shape[0]
    @property
    def rank(self):return self.basis.shape[1]
    @property
    def nbytes(self):return self.basis.nbytes
    @property
    def norm_bounds(self):
        delta=float(np.linalg.norm(self.basis.T@self.basis-np.eye(self.rank),ord='fro'))+32*np.finfo(float).eps*max(self.dimension,self.rank)
        return (max(0.,1-delta)**.5,(1+delta)**.5)
    @property
    def fingerprint(self):return sha256(self.kind.encode()+b'\0'+self.source_tag.encode()+b'\0'+repr(self.basis.shape).encode()+b'\0'+self.basis.tobytes()).hexdigest()
    def expand(self,a):return self.basis@a


@dataclass(frozen=True)
class RecoveryCaps:
    max_fft_width:int=4096
    max_gram_cells:int=65536
    max_projection_cells:int=65536
    max_scratch_cells:int=262144
    max_payload_bytes:int=2**20
    max_sparse_columns:int=512
    def __post_init__(self):
        if any(type(x)!=int or x<1 for x in vars(self).values()):raise ValueError('positive finite recovery resource caps required')


@dataclass(frozen=True)
class Recovery:
    status:str
    value:np.ndarray|None
    residual_norm:float|None
    error_bound:float|None
    coefficient_norm:float|None
    numerical_slack:float|None
    support:tuple[int,...]|None
    inference_only:bool=True
    @property
    def execution_permitted(self):return False


@dataclass(frozen=True)
class ConditionalAcquisition:
    model:object|None
    status:str
    diagnostics:dict


def _validate_limits(condition_cap,min_gain):
    if not np.isfinite([condition_cap,min_gain]).all()or condition_cap<1 or min_gain<=0:raise ValueError('positive finite conditioning/gain limits required')


def _error_result(model,z,x,noise_bound,max_error_bound,support=None):
    if not np.isfinite([noise_bound,max_error_bound]).all()or noise_bound<0 or max_error_bound<0:raise ValueError('finite nonnegative observation noise/error budgets required')
    z=_real(z,(model.op.width,),'observation')
    if not np.isfinite(x).all():return Recovery('nonfinite_numerical_refused',None,None,None,None,None,support)
    x=_real(x,(model.dimension,),'candidate')
    try:predicted=model.bind(x)
    except FloatingPointError:return Recovery('nonfinite_numerical_refused',None,None,None,None,None,support)
    r=float(np.linalg.norm(z-predicted));norm=float(np.linalg.norm(x))
    if not np.isfinite([r,norm]).all():return Recovery('nonfinite_numerical_refused',None,None,None,None,None,support)
    # Conservative numerical guard for arithmetic, not interval arithmetic.
    slack=128*np.finfo(float).eps*max(model.op.width,model.dimension)*(float(np.linalg.norm(z))+model.upper_gain*norm+np.finfo(float).tiny)
    bound=(r+noise_bound+slack)/model.lower_gain
    if not np.isfinite([bound,slack]).all():return Recovery('nonfinite_numerical_refused',None,r,None,norm,None,support)
    if r>noise_bound+slack:return Recovery('residual_refused',None,r,bound,norm,slack,support)
    if bound>max_error_bound:return Recovery('uncertainty_refused',None,r,bound,norm,slack,support)
    return Recovery('conditional_recovered',_frozen(x,np.float64),r,bound,norm,slack,support)


@dataclass(frozen=True,eq=False)
class ConditionalModel:
    op:TensorSketch
    known_side:str
    known:np.ndarray
    certificate:CoordinateCertificate|SubspaceCertificate
    addr:np.ndarray
    projection:np.ndarray # signed vector for support or K×r grouped projected columns
    spectrum:np.ndarray
    factor:np.ndarray # lower Cholesky of A^T A
    lower_gain:float
    upper_gain:float
    def __post_init__(self):
        for k,dt in (('known',np.float64),('addr',np.int64),('projection',np.float64),('spectrum',np.complex128),('factor',np.float64)):
            object.__setattr__(self,k,_frozen(getattr(self,k),dt))
    @property
    def dimension(self):return self.certificate.dimension
    @property
    def payload_bytes(self):return self.op.nbytes+self.certificate.nbytes+sum(getattr(self,k).nbytes for k in ('known','addr','projection','spectrum','factor'))
    def bind(self,x):return self.op.bind_fast(x,self.known,'event')if self.known_side=='right'else self.op.bind_fast(self.known,x,'event')
    def solve_coefficients(self,z):
        """Numerical candidate only; `recover` applies uncertainty gate."""
        z=_real(z,(self.op.width,),'observation')
        # A^T z = H^T circular correlation(b,z), exact mathematically.
        corr=np.fft.irfft(np.conj(self.spectrum)*np.fft.rfft(z),n=self.op.width)
        rhs=corr[self.addr]
        if isinstance(self.certificate,CoordinateCertificate):rhs=self.projection*rhs
        else:rhs=self.projection.T@rhs
        return cho_solve((self.factor,True),rhs,check_finite=False)
    def recover(self,z,*,noise_bound,max_error_bound):
        if not np.isfinite([noise_bound,max_error_bound]).all()or noise_bound<0 or max_error_bound<0:raise ValueError('finite nonnegative uncertainty budget')
        a=self.solve_coefficients(z);x=self.certificate.expand(a)
        support=self.certificate.indices if isinstance(self.certificate,CoordinateCertificate)and self.certificate.kind in ('external_support','inferred_support')else None
        return _error_result(self,z,x,noise_bound,max_error_bound,support)


def prepare_conditional(op,known,certificate,*,known_side='right',caps=RecoveryCaps(),condition_cap=1000.,min_gain=1e-10):
    start=perf_counter();_validate_limits(condition_cap,min_gain);uh,us,kh,ks=_side(op,known_side);y=_real(known,(len(kh),),'known operand')
    if not isinstance(certificate,(CoordinateCertificate,SubspaceCertificate))or certificate.dimension!=len(uh)or not isinstance(caps,RecoveryCaps):raise ValueError('matching declared recovery domain and caps required')
    n,r,m=len(uh),certificate.rank,op.width;diag={'domain':certificate.kind,'certificate_sha256':certificate.fingerprint,'known_sha256':_sha(y),'known_side':known_side,'unknown_dim':n,'rank':r,'width':m,'condition_cap':condition_cap,'min_gain':min_gain}
    def finish(status,model=None):
        diag['prepare_seconds']=perf_counter()-start;return ConditionalAcquisition(model,status,diag)
    if m>caps.max_fft_width or r*r>caps.max_gram_cells:return finish('budget_refused')
    b,_=_count(y,kh,ks,m);B=np.fft.rfft(b)
    if not np.isfinite(B).all():return finish('nonfinite_known_refused')
    diag['known_sketch_nnz']=int(np.count_nonzero(b));diag['fourier_abs_min']=float(np.min(np.abs(B)));diag['fourier_abs_max']=float(np.max(np.abs(B)))
    if not np.any(b):return finish('known_factor_zero_refused')
    if r>m:return finish('measurement_rank_refused')
    if isinstance(certificate,CoordinateCertificate):
        ix=np.array(certificate.indices,dtype=int);addr=uh[ix];proj=us[ix].astype(float);K=len(addr)
        diag['distinct_hash_addresses']=len(np.unique(addr))
        if len(np.unique(addr))!=len(addr):return finish('hash_collision_refused')
        scratch=6*r*r+2*r
    else:
        addr,inv=np.unique(uh,return_inverse=True);K=len(addr)
        diag['distinct_hash_addresses']=K
        if K<r:return finish('hash_rank_refused')
        scratch=4*K*K+4*K*r+5*r*r
        projected_payload=op.nbytes+certificate.nbytes+y.nbytes+8*K+8*K*r+16*(m//2+1)+8*r*r
        if K*r>caps.max_projection_cells or K*K>caps.max_gram_cells or scratch>caps.max_scratch_cells or projected_payload>caps.max_payload_bytes:return finish('budget_refused')
        proj=np.zeros((K,r),float);np.add.at(proj,inv,us[:,None]*certificate.basis)
        try:hs=np.linalg.svd(proj,compute_uv=False)
        except np.linalg.LinAlgError:return finish('projection_solver_refused')
        if hs[-1]<=64*np.finfo(float).eps*max(K,r)*hs[0]:return finish('hash_rank_refused')
        scratch=4*K*K+4*K*r+5*r*r
    expected=op.nbytes+certificate.nbytes+y.nbytes+8*K+proj.nbytes+16*(m//2+1)+8*r*r
    diag.update(model_payload_bound=expected,scratch_matrix_elements=scratch)
    if expected>caps.max_payload_bytes or scratch>caps.max_scratch_cells:return finish('budget_refused')
    corr=np.fft.irfft(np.abs(B)**2,n=m);Kmat=corr[(addr[:,None]-addr[None,:])%m]
    if isinstance(certificate,CoordinateCertificate):G=proj[:,None]*Kmat*proj[None,:]
    else:G=proj.T@Kmat@proj
    G=(G+G.T)/2
    if not np.isfinite(G).all():return finish('nonfinite_gram_refused')
    try:ev=np.linalg.eigvalsh(G)
    except np.linalg.LinAlgError:return finish('spectral_solver_refused')
    top=max(float(ev[-1]),0.)
    # A scaled numerical guard against near cancellation, including FFT
    # spectral work and Gram basis products. Not a formal interval proof.
    margin=128*np.finfo(float).eps*max(m,K,r)*max(top,float(abs(corr[0]))*max(1.,K if isinstance(certificate,SubspaceCertificate)else 1))
    lo=float(ev[0])-margin;hi=top+margin
    diag.update(gram_eigen_min=float(ev[0]),gram_eigen_max=top,gram_safety_margin=margin,lower_gain_est=max(0.,lo)**.5,upper_gain_est=hi**.5)
    basis_min,basis_max=certificate.norm_bounds;gain_lo=max(0.,lo)**.5/basis_max;gain_hi=hi**.5/max(basis_min,np.finfo(float).tiny)
    if not np.isfinite([gain_lo,gain_hi]).all()or gain_lo<=min_gain or gain_lo<=gain_hi/condition_cap:return finish('spectral_condition_refused')
    try:L=np.linalg.cholesky(G)
    except np.linalg.LinAlgError:return finish('cholesky_refused')
    model=ConditionalModel(op,known_side,y,certificate,addr,proj,B,L,gain_lo,gain_hi)
    if model.payload_bytes>caps.max_payload_bytes:raise RuntimeError('internal payload bound mismatch')
    diag.update(condition_est=gain_hi/gain_lo,model_payload_bytes=model.payload_bytes)
    return finish('qualified',model)


def induced_dense(op,known,certificate,known_side='right',*,explicit_outer=False):
    """Strong reference A over the same compressed observations. Outer mode
    independently forms each coordinate's signed outer-hash column with
    supplied known factor; never materializes a hidden unknown target.
    """
    uh,us,kh,ks=_side(op,known_side);y=_real(known,(len(kh),),'known operand');m=op.width
    if certificate.dimension!=len(uh):raise ValueError('domain mismatch')
    ix=np.asarray(certificate.indices)if isinstance(certificate,CoordinateCertificate)else np.arange(len(uh))
    if explicit_outer:
        a=np.stack([np.bincount((int(uh[i])+kh)%m,weights=float(us[i])*ks*y,minlength=m)for i in ix],axis=1)
    else:
        b,_=_count(y,kh,ks,m);a=b[(np.arange(m)[:,None]-uh[ix][None,:])%m]*us[ix][None,:]
    return a if isinstance(certificate,CoordinateCertificate)else a@certificate.basis


@dataclass(frozen=True,eq=False)
class DenseRecoveryModel:
    op:TensorSketch
    known_side:str
    known:np.ndarray
    certificate:CoordinateCertificate|SubspaceCertificate
    pinv:np.ndarray
    lower_gain:float
    upper_gain:float
    def __post_init__(self):
        object.__setattr__(self,'known',_frozen(self.known,np.float64));object.__setattr__(self,'pinv',_frozen(self.pinv,np.float64))
    @property
    def dimension(self):return self.certificate.dimension
    @property
    def payload_bytes(self):return self.op.nbytes+self.known.nbytes+self.certificate.nbytes+self.pinv.nbytes
    def bind(self,x):return self.op.bind_fast(x,self.known,'event')if self.known_side=='right'else self.op.bind_fast(self.known,x,'event')
    def recover(self,z,*,noise_bound,max_error_bound):
        if not np.isfinite([noise_bound,max_error_bound]).all()or noise_bound<0 or max_error_bound<0:raise ValueError('finite nonnegative uncertainty budget')
        z=_real(z,(self.op.width,),'observation');x=self.certificate.expand(self.pinv@z)
        return _error_result(self,z,x,noise_bound,max_error_bound,self.certificate.indices if isinstance(self.certificate,CoordinateCertificate)and self.certificate.kind in ('external_support','inferred_support')else None)


def prepare_dense(op,known,certificate,*,known_side='right',condition_cap=1000.,min_gain=1e-10,explicit_outer=False,max_matrix_cells=2**20,max_payload_bytes=2**24):
    start=perf_counter();_validate_limits(condition_cap,min_gain)
    rows=op.width;cols=certificate.rank if isinstance(certificate,CoordinateCertificate)else certificate.dimension
    payload=op.nbytes+certificate.nbytes+8*np.asarray(known).size+8*rows*certificate.rank
    if rows*cols>max_matrix_cells or payload>max_payload_bytes:return ConditionalAcquisition(None,'dense_budget_refused',{'matrix_cells':rows*cols,'payload_bound':payload})
    A=induced_dense(op,known,certificate,known_side,explicit_outer=explicit_outer)
    if not np.isfinite(A).all():return ConditionalAcquisition(None,'dense_nonfinite_refused',{})
    try:u,s,vh=np.linalg.svd(A,full_matrices=False)
    except np.linalg.LinAlgError:return ConditionalAcquisition(None,'dense_solver_refused',{})
    margin=128*np.finfo(float).eps*max(A.shape)*(float(s[0])if len(s)else 0.);lo=float(s[-1])-margin;hi=float(s[0])+margin
    d={'sv_min':float(s[-1]),'sv_max':float(s[0]),'safety_margin':margin,'rank':int(np.sum(s>max(margin,min_gain,hi/condition_cap))),'matrix_bytes':A.nbytes,'prepare_seconds':0.}
    basis_min,basis_max=certificate.norm_bounds;gain_lo=lo/basis_max;gain_hi=hi/max(basis_min,np.finfo(float).tiny)
    if len(s)<certificate.rank or gain_lo<=min_gain or gain_lo<=gain_hi/condition_cap or s[0]==0:
        d['prepare_seconds']=perf_counter()-start;return ConditionalAcquisition(None,'dense_rank_condition_refused',d)
    pinv=(vh.T/s[None,:])@u.T;model=DenseRecoveryModel(op,known_side,np.asarray(known),certificate,pinv,gain_lo,gain_hi);d.update(prepare_seconds=perf_counter()-start,model_payload_bytes=model.payload_bytes)
    return ConditionalAcquisition(model,'qualified',d)


@dataclass(frozen=True,eq=False)
class SparseRecoveryModel:
    op:TensorSketch
    known_side:str
    known:np.ndarray
    spectrum:np.ndarray
    dimension:int
    max_support:int
    lower_gain:float
    upper_gain:float
    coherence:float
    caps:RecoveryCaps
    condition_cap:float
    min_gain:float
    def __post_init__(self):
        object.__setattr__(self,'known',_frozen(self.known,np.float64));object.__setattr__(self,'spectrum',_frozen(self.spectrum,np.complex128))
    @property
    def payload_bytes(self):return self.op.nbytes+self.known.nbytes+self.spectrum.nbytes
    def bind(self,x):return self.op.bind_fast(x,self.known,'event')if self.known_side=='right'else self.op.bind_fast(self.known,x,'event')
    def recover(self,z,*,noise_bound,max_error_bound):
        if not np.isfinite([noise_bound,max_error_bound]).all()or noise_bound<0 or max_error_bound<0:raise ValueError('finite nonnegative uncertainty budget')
        z=_real(z,(self.op.width,),'observation');uh,us,_,_=_side(self.op,self.known_side);r=z.copy();selected=[];x=np.zeros(self.dimension)
        for _ in range(self.max_support):
            # Stopping slack is an arithmetic allowance, not a new noise model.
            if np.linalg.norm(r)<=noise_bound+128*np.finfo(float).eps*max(self.op.width,self.dimension)*max(float(np.linalg.norm(z)),1e-300):break
            corr=np.fft.irfft(np.conj(self.spectrum)*np.fft.rfft(r),n=self.op.width);score=np.abs(corr[uh]*us)
            if selected:score[selected]=-np.inf
            k=int(np.argmax(score));selected.append(k)
            if not np.isfinite(score[k])or score[k]==0:break
            c=CoordinateCertificate(self.dimension,tuple(selected),'inferred from observed sketch, not source asserted','inferred_support')
            acq=prepare_conditional(self.op,self.known,c,known_side=self.known_side,caps=self.caps,condition_cap=self.condition_cap,min_gain=self.min_gain)
            if acq.model is None:return Recovery('inferred_support_condition_refused',None,float(np.linalg.norm(r)),None,None,None,tuple(sorted(selected)))
            x=c.expand(acq.model.solve_coefficients(z));r=z-self.bind(x)
        # Uniform lower gain for differences of two k-sparse vectors.
        return _error_result(self,z,x,noise_bound,max_error_bound,tuple(map(int,np.flatnonzero(x))))


def prepare_unknown_sparse(op,known,max_support,*,known_side='right',caps=RecoveryCaps(),condition_cap=1000.,min_gain=1e-10):
    """Sufficient uniform coherence certificate for unknown support.

    If all pairwise normalized column inner products ≤μ and
    1-(2k-1)μ>0, every ≤2k-column submatrix has lower singular gain
    >= column_norm*sqrt(1-(2k-1)μ). No sparse inverse is asserted when
    this sufficient (not necessary) condition fails. OMP candidate then
    must independently pass residual + uncertainty budget.
    """
    start=perf_counter();_validate_limits(condition_cap,min_gain);uh,us,kh,ks=_side(op,known_side);y=_real(known,(len(kh),),'known operand');n=len(uh);m=op.width
    if type(max_support)!=int or not 1<=max_support<=n or not isinstance(caps,RecoveryCaps):raise ValueError('declared sparse upper bound required')
    # For 2k>n, differences have at most n distinct coordinates.
    s=min(2*max_support,n);d={'kind':'unknown_support','max_support':max_support,'difference_support_cap':s,'unknown_dim':n,'width':m,'known_sha256':_sha(y)}
    def finish(status,model=None):d['prepare_seconds']=perf_counter()-start;return ConditionalAcquisition(model,status,d)
    if m>caps.max_fft_width or n>caps.max_sparse_columns or n*n>caps.max_gram_cells or 3*n*n>caps.max_scratch_cells or 6*max_support**2>caps.max_scratch_cells or max_support**2>caps.max_gram_cells:return finish('budget_refused')
    base=op.nbytes+y.nbytes+16*(m//2+1);temporary=base+24*max_support+8*max_support**2
    d.update(persistent_payload_bound=base,conditional_temporary_payload_bound=temporary)
    if base+temporary>caps.max_payload_bytes:return finish('budget_refused')
    b,_=_count(y,kh,ks,m);B=np.fft.rfft(b);corr=np.fft.irfft(abs(B)**2,n=m);diag=float(corr[0])
    if not np.isfinite(corr).all():return finish('nonfinite_known_refused')
    if diag<=0:return finish('known_factor_zero_refused')
    if len(np.unique(uh))!=n:return finish('uniform_hash_collision_refused')
    v=np.abs(corr[(uh[:,None]-uh[None,:])%m]);np.fill_diagonal(v,0.)
    mu=float(np.max(v)/diag);margin=128*np.finfo(float).eps*max(m,n);mu_upper=mu+margin;lo=diag*(1-(s-1)*mu_upper-margin);hi=diag*(1+(s-1)*mu_upper+margin)
    d.update(coherence=mu,coherence_upper=mu_upper,uniform_lower_gain_est=max(0.,lo)**.5,uniform_upper_gain_est=hi**.5)
    if lo<=min_gain**2 or lo<=hi/condition_cap**2:return finish('uniform_coherence_refused')
    model=SparseRecoveryModel(op,known_side,y,B,n,max_support,lo**.5,hi**.5,mu_upper,caps,condition_cap,min_gain);d['model_payload_bytes']=model.payload_bytes
    return finish('qualified',model)
