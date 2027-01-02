"""Small actor-balanced directed retrieval geometry, detached numeric model."""
from dataclasses import dataclass,field
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

_MODES=('raw_diagonal','cross_diagonal','cross_full','phase_diagonal')
def features(x,y,mode):
    x,y=np.asarray(x),np.asarray(y)
    if mode not in _MODES or x.ndim!=2 or y.ndim!=2 or x.shape[1]!=y.shape[1]or not 1<=x.shape[1]<=256 or not np.isfinite(x).all()or not np.isfinite(y).all():raise ValueError('bounded compatible observation coordinates')
    D=x.shape[1]
    if mode=='phase_diagonal':
        if not np.allclose(abs(x),1.,rtol=0,atol=1e-8)or not np.allclose(abs(y),1.,rtol=0,atol=1e-8):raise ValueError('unit phase planes')
        return (1.-np.real(x[:,None,:].conj()*y[None,:,:]))/D
    if np.iscomplexobj(x)or np.iscomplexobj(y):raise ValueError('real observation coordinates')
    if mode=='raw_diagonal':return (x[:,None,:]-y[None,:,:])**2/D
    penalty=np.broadcast_to(y[None,:,:]**2,(len(x),len(y),D))
    if mode=='cross_diagonal':interaction=-2*x[:,None,:]*y[None,:,:]
    else:
        if D>32:raise ValueError('bounded full directed operator')
        interaction=(-2*x[:,None,:,None]*y[None,:,None,:]).reshape(len(x),len(y),D*D)
    return np.concatenate((interaction,penalty),axis=-1)/D

def reference(dim,mode):
    if mode in ('raw_diagonal','phase_diagonal'):return np.ones(dim),tuple((0.,8.)for _ in range(dim))
    if mode=='cross_diagonal':return np.ones(2*dim),tuple([(-8.,8.)]*dim+[(0.,8.)]*dim)
    return np.concatenate((np.eye(dim).ravel(),np.ones(dim))),tuple([(-8.,8.)]*(dim*dim)+[(0.,8.)]*dim)

def dataset(x,y,g,mode):
    x,y,g=np.asarray(x),np.asarray(y),np.asarray(g)
    if len(x)!=len(y)or g.shape!=(len(x),)or not len(x)or len(set(g))<2:raise ValueError('paired actual group inventory')
    sizes={i:np.count_nonzero(g==i)for i in set(g)}
    if max(sizes.values())>256:raise ValueError('bounded candidate inventory')
    f0=features(x[:1],y[:1],mode);d=f0.shape[-1]
    F=np.zeros((len(x),max(sizes.values()),d));mask=np.zeros(F.shape[:2],bool);t=np.empty(len(x),int);w=np.empty(len(x))
    for group,n in sizes.items():
        ids=np.flatnonzero(g==group);v=features(x[ids],y[ids],mode);F[ids,:n]=v;mask[ids,:n]=True;t[ids]=np.arange(n);w[ids]=1/(len(sizes)*n)
    return F,mask,t,w

def objective(theta,F,mask,t,w,center,reg):
    s=F@theta;logits=np.where(mask,-s,-np.inf);logZ=logsumexp(logits,axis=1)
    probs=np.exp(logits-logZ[:,None]);pos=F[np.arange(len(t)),t];delta=theta-center
    loss=float(w@(s[np.arange(len(t)),t]+logZ)+reg*np.mean(delta**2))
    grad=w@(pos-np.einsum('ij,ijk->ik',probs,F))+2*reg*delta/len(theta)
    return loss,grad

@dataclass(frozen=True)
class ContrastiveOrientation:
    mode:str
    source_view:str
    target_view:str
    dimension:int
    coefficients:tuple
    regularization:float
    steps:int
    converged:bool
    execution_permitted:bool=field(default=False,init=False)
    @property
    def model_bytes(self):return 8*len(self.coefficients)
    @property
    def metric(self):return self.mode in ('raw_diagonal','phase_diagonal')
    def score(self,x,y,*,source_view,target_view):
        if (source_view,target_view)!=(self.source_view,self.target_view)or np.asarray(x).shape[1]!=self.dimension:raise ValueError('typed directed view mismatch')
        return features(x,y,self.mode)@np.asarray(self.coefficients)

def fit_contrastive(x,y,g,*,mode,source_view,target_view,reg=.01,maxiter=96,_prepared=None):
    if type(source_view)is not str or type(target_view)is not str or source_view==target_view or not source_view or not target_view or not 1e-6<=reg<=10 or type(maxiter)is not int or not 1<=maxiter<=256:raise ValueError('bounded explicit directed fit')
    X=np.asarray(x);d=X.shape[1];center,bounds=reference(d,mode)
    F,mask,t,w=dataset(x,y,g,mode)if _prepared is None else _prepared
    opt=minimize(objective,center,args=(F,mask,t,w,center,reg),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':maxiter,'ftol':1e-10,'gtol':1e-7})
    if not np.isfinite(opt.x).all():raise ValueError('nonfinite orientation optimization')
    return ContrastiveOrientation(mode,source_view,target_view,d,tuple(map(float,opt.x)),float(reg),int(opt.nit),bool(opt.success))
