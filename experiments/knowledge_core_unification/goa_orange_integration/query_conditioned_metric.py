"""Detached query-conditioned positive target metric and equal-budget affine control."""
from dataclasses import dataclass,field
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,expit

def _matrix(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if x.ndim!=2 or y.ndim!=2 or x.shape[1]!=y.shape[1]or not 2<=x.shape[1]<=32 or not len(x)or not len(y)or not np.isfinite(x).all()or not np.isfinite(y).all():raise ValueError('bounded compatible real coordinates')
    return x,y

def paired_inventory(x,y,g):
    x,y=_matrix(x,y);g=np.asarray(g)
    if len(x)!=len(y)or g.shape!=(len(x),)or len(set(g))<2:raise ValueError('paired actual group inventory')
    sizes={i:np.count_nonzero(g==i)for i in set(g)}
    if max(sizes.values())>256:raise ValueError('bounded candidate inventory')
    Y=np.zeros((len(x),max(sizes.values()),x.shape[1]));mask=np.zeros(Y.shape[:2],bool);t=np.empty(len(x),int);w=np.empty(len(x))
    for group,n in sizes.items():
        ids=np.flatnonzero(g==group);v=y[ids];Y[ids,:n]=v[None];mask[ids,:n]=True;t[ids]=np.arange(n);w[ids]=1/(len(sizes)*n)
    return x,Y,Y**2,mask,t,w

def center_for(D,mode):
    if mode=='conditional':return np.r_[np.ones(D),np.full(D,np.log(np.expm1(1.))),np.zeros(D*(D-1))]
    if mode=='full_affine':return np.r_[np.eye(D).ravel(),np.zeros(D)]
    raise ValueError('explicit conditional or affine mode')

def conditioned_objective(theta,x,Y,Y2,mask,t,w,center,reg,mode):
    D=x.shape[1]
    if mode=='conditional':
        a=theta[:D];b=theta[D:2*D];B=theta[2*D:].reshape(D,D-1)
        phi=np.tanh(x[:,:D-1]);z=b+phi@B.T;p=np.logaddexp(0.,z)
        s=(np.einsum('nd,nmd->nm',p,Y2)-2*np.einsum('nd,nmd->nm',x*a,Y))/D
    elif mode=='full_affine':
        W=theta[:D*D].reshape(D,D);b=theta[D*D:];z=x@W+b
        s=(np.sum(Y2,axis=-1)-2*np.einsum('nd,nmd->nm',z,Y))/D
    else:raise ValueError('explicit conditioned mode')
    logits=np.where(mask,-s,-np.inf);logZ=logsumexp(logits,axis=1);probs=np.exp(logits-logZ[:,None])
    Q=-probs;Q[np.arange(len(t)),t]+=1.;Q*=w[:,None]
    local=np.einsum('nm,nmd->nd',Q,Y)*(-2./D)
    if mode=='conditional':
        dp=np.einsum('nm,nmd->nd',Q,Y2)/D*expit(z)
        grad=np.r_[np.sum(local*x,axis=0),dp.sum(0),(dp.T@phi).ravel()]
    else:grad=np.r_[(x.T@local).ravel(),local.sum(0)]
    delta=theta-center
    return float(w@(s[np.arange(len(t)),t]+logZ)+reg*np.mean(delta**2)),grad+2*reg*delta/len(theta)

@dataclass(frozen=True)
class QueryConditionedMetric:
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
    def penalty(self,x,context=None):
        x=np.asarray(x,dtype=np.float64);D=self.dimension
        if self.mode!='conditional'or x.ndim!=2 or x.shape[1]!=D or not np.isfinite(x).all():raise ValueError('bounded conditional query')
        c=x if context is None else np.asarray(context,dtype=np.float64)
        if c.shape!=x.shape or not np.isfinite(c).all():raise ValueError('compatible explicit context intervention')
        q=np.asarray(self.coefficients);return np.logaddexp(0.,q[D:2*D]+np.tanh(c[:,:D-1])@q[2*D:].reshape(D,D-1).T)
    def score(self,x,y,*,source_view,target_view,context=None):
        x,y=_matrix(x,y);D=self.dimension
        if (source_view,target_view)!=(self.source_view,self.target_view)or x.shape[1]!=D:raise ValueError('typed directed view mismatch')
        q=np.asarray(self.coefficients)
        if self.mode=='conditional':
            p=self.penalty(x,context=context)
            return (p@(y*y).T-2*(x*q[:D])@y.T)/D
        if context is not None:raise ValueError('context intervention only conditional metric')
        if self.mode!='full_affine':raise ValueError('explicit orientation mode')
        z=x@q[:D*D].reshape(D,D)+q[D*D:]
        return np.mean((z[:,None,:]-y[None,:,:])**2,axis=-1)

def fit_query_conditioned(x,y,g,*,mode,source_view,target_view,reg=.01,maxiter=128,prepared=None):
    x,y=_matrix(x,y);D=x.shape[1]
    if type(source_view)is not str or type(target_view)is not str or not source_view or not target_view or source_view==target_view or not 1e-6<=reg<=10 or type(maxiter)is not int or not 1<=maxiter<=256:raise ValueError('bounded typed conditional fit')
    center=center_for(D,mode);fields=paired_inventory(x,y,g)if prepared is None else prepared
    opt=minimize(conditioned_objective,center,args=(*fields,center,reg,mode),jac=True,method='L-BFGS-B',bounds=[(-8.,8.)]*len(center),options={'maxiter':maxiter,'ftol':1e-10,'gtol':1e-7})
    if not np.isfinite(opt.x).all():raise ValueError('nonfinite orientation optimization')
    return QueryConditionedMetric(mode,source_view,target_view,D,tuple(map(float,opt.x)),float(reg),int(opt.nit),bool(opt.success))
