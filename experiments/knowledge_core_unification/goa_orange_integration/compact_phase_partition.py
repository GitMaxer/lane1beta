"""Matrix-free detached high-dimensional local partition and equal-budget sparse banded controls."""
from dataclasses import dataclass,field
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp

def _matrix(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if x.ndim!=2 or y.ndim!=2 or x.shape[1]!=y.shape[1]or not 4<=x.shape[1]<=512 or not len(x)or not len(y)or not np.isfinite(x).all()or not np.isfinite(y).all():raise ValueError('bounded compatible high-dimensional coordinates')
    return x,y

def _offsets(K):
    if K!=4:raise ValueError('explicit four-block/offset inventory')
    return (0,1,-1,2)

def gates(x,K=4):
    x=np.asarray(x,dtype=float);_offsets(K)
    if x.ndim!=2 or x.shape[1]%K or not 4<=x.shape[1]<=512 or not len(x)or not np.isfinite(x).all():raise ValueError('compatible source block context')
    d=x.shape[1]//K
    return softmax(x.reshape(len(x),K,d).mean(-1)*np.sqrt(d),axis=1)

def paired_phase_inventory(x,y,g):
    x,y=_matrix(x,y);g=np.asarray(g)
    if len(x)!=len(y)or g.shape!=(len(x),)or len(set(g))<2:raise ValueError('actor-paired source inventory')
    sizes={i:np.count_nonzero(g==i)for i in set(g)}
    if max(sizes.values())>256:raise ValueError('bounded candidate pool')
    Y=np.zeros((len(x),max(sizes.values()),x.shape[1]));mask=np.zeros(Y.shape[:2],bool);t=np.empty(len(x),int);w=np.empty(len(x))
    for group,n in sizes.items():
        ids=np.flatnonzero(g==group);v=y[ids];Y[ids,:n]=v[None];mask[ids,:n]=True;t[ids]=np.arange(n);w[ids]=1/(len(sizes)*n)
    return x,Y,Y**2,mask,t,w

def center_for(D,K,mode):
    if mode=='partition':return np.ones((K+1)*D),[(-8.,8.)]*D+[(0.,8.)]*(K*D)
    if mode=='banded':
        W=np.zeros((K,D));W[0]=1.
        return np.r_[W.ravel(),np.ones(D)],[(-8.,8.)]*(K*D)+[(0.,8.)]*D
    if mode=='diagonal':return np.ones(D),[(0.,8.)]*D
    raise ValueError('explicit partition/banded/diagonal mode')

def phase_objective(theta,x,Y,Y2,mask,t,w,center,reg,mode,K,context_gates,shifted):
    D=x.shape[1]
    if mode=='partition':
        a=theta[:D];P=theta[D:].reshape(K,D);p=context_gates@P
        s=(np.einsum('nd,nmd->nm',p,Y2)-2*np.einsum('nd,nmd->nm',x*a,Y))/D
    elif mode=='banded':
        W=theta[:K*D].reshape(K,D);p=theta[K*D:];z=np.sum(shifted*W[:,None,:],axis=0)
        s=(Y2@p-2*np.einsum('nd,nmd->nm',z,Y))/D
    else:
        p=theta;s=(Y2@p-2*np.einsum('nd,nmd->nm',x*p,Y))/D
    logits=np.where(mask,-s,-np.inf);logZ=logsumexp(logits,axis=1);probs=np.exp(logits-logZ[:,None])
    Q=-probs;Q[np.arange(len(t)),t]+=1.;Q*=w[:,None]
    local=np.einsum('nm,nmd->nd',Q,Y)*(-2./D);dp=np.einsum('nm,nmd->nd',Q,Y2)/D
    if mode=='partition':grad=np.r_[np.sum(local*x,axis=0),(context_gates.T@dp).ravel()]
    elif mode=='banded':grad=np.r_[(shifted*local[None]).sum(1).ravel(),dp.sum(0)]
    else:grad=(local*x+dp).sum(0)
    delta=theta-center
    return float(w@(s[np.arange(len(t)),t]+logZ)+reg*np.mean(delta**2)),grad+2*reg*delta/len(theta)

@dataclass(frozen=True)
class CompactPhaseMetric:
    mode:str
    source_view:str
    target_view:str
    dimension:int
    blocks:int
    coefficients:tuple
    regularization:float
    steps:int
    converged:bool
    execution_permitted:bool=field(default=False,init=False)
    @property
    def model_bytes(self):return 8*len(self.coefficients)
    def penalty(self,x,context=None):
        x=np.asarray(x,dtype=float);D=self.dimension
        if self.mode!='partition'or x.ndim!=2 or x.shape[1]!=D:raise ValueError('typed local partition query')
        c=x if context is None else np.asarray(context,dtype=float)
        if c.shape!=x.shape:raise ValueError('compatible explicit context intervention')
        q=np.asarray(self.coefficients);p=gates(c,self.blocks)@q[D:].reshape(self.blocks,D)
        if (p<0).any():raise ValueError('nonnegative local penalty')
        return p
    def score(self,x,y,*,source_view,target_view,context=None):
        x,y=_matrix(x,y);D=self.dimension;K=self.blocks;q=np.asarray(self.coefficients)
        if (source_view,target_view)!=(self.source_view,self.target_view)or x.shape[1]!=D:raise ValueError('typed source/target view mismatch')
        if self.mode=='partition':return (self.penalty(x,context=context)@(y*y).T-2*(x*q[:D])@y.T)/D
        if context is not None:raise ValueError('context intervention only local partition')
        if self.mode=='banded':
            W=q[:K*D].reshape(K,D);z=sum(np.roll(x,-o,axis=1)*a for o,a in zip(_offsets(K),W,strict=True))
            return ((y*y)@q[K*D:])[None,:]/D-2*z@y.T/D
        if self.mode=='diagonal':return ((y*y)@q)[None,:]/D-2*(x*q)@y.T/D
        raise ValueError('explicit phase metric mode')

def fit_compact_phase(x,y,g,*,mode,source_view,target_view,K=4,reg=.01,maxiter=128,prepared=None):
    x,y=_matrix(x,y);D=x.shape[1];_offsets(K)
    if D%K or type(source_view)is not str or type(target_view)is not str or not source_view or not target_view or source_view==target_view or not 1e-6<=reg<=10 or type(maxiter)is not int or not 1<=maxiter<=256:raise ValueError('bounded typed phase fit')
    center,bounds=center_for(D,K,mode);fields=paired_phase_inventory(x,y,g)if prepared is None else prepared
    cg=gates(x,K)if mode=='partition'else None;shifted=np.stack([np.roll(x,-o,axis=1)for o in _offsets(K)])if mode=='banded'else None
    opt=minimize(phase_objective,center,args=(*fields,center,reg,mode,K,cg,shifted),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':maxiter,'ftol':1e-10,'gtol':1e-7})
    if not np.isfinite(opt.x).all():raise ValueError('nonfinite orientation optimization')
    return CompactPhaseMetric(mode,source_view,target_view,D,K,tuple(map(float,opt.x)),float(reg),int(opt.nit),bool(opt.success))

def encode_phase(raw,A):
    raw=np.asarray(raw,dtype=float);A=np.asarray(A,dtype=float)
    if raw.ndim!=2 or A.ndim!=2 or raw.shape[1]!=A.shape[1]or not 2<=len(A)<=256 or not np.isfinite(raw).all()or not np.isfinite(A).all():raise ValueError('bounded paired phase projection')
    z=2*np.pi*np.remainder(raw@A.T,1.);return np.stack((np.cos(z),np.sin(z)),axis=-1).reshape(len(raw),2*len(A))
