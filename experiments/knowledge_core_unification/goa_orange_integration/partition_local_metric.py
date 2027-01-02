"""Detached convex learned target metric in a fixed source-local partition of unity."""
from dataclasses import dataclass,field
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from .query_conditioned_metric import _matrix,paired_inventory

def partition(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or not 2<=x.shape[1]<=32 or not len(x)or not np.isfinite(x).all():raise ValueError('bounded same-view context coordinates')
    return softmax(np.c_[x[:,:-1],np.zeros(len(x))],axis=1)

def partition_objective(theta,x,Y,Y2,mask,t,w,center,reg,gates):
    D=x.shape[1];a=theta[:D];P=theta[D:].reshape(D,D);p=gates@P
    s=(np.einsum('nd,nmd->nm',p,Y2)-2*np.einsum('nd,nmd->nm',x*a,Y))/D
    logits=np.where(mask,-s,-np.inf);logZ=logsumexp(logits,axis=1);probs=np.exp(logits-logZ[:,None])
    Q=-probs;Q[np.arange(len(t)),t]+=1.;Q*=w[:,None]
    local=np.einsum('nm,nmd->nd',Q,Y)*(-2./D);dp=np.einsum('nm,nmd->nd',Q,Y2)/D
    grad=np.r_[np.sum(local*x,axis=0),(gates.T@dp).ravel()];delta=theta-center
    return float(w@(s[np.arange(len(t)),t]+logZ)+reg*np.mean(delta**2)),grad+2*reg*delta/len(theta)

@dataclass(frozen=True)
class PartitionLocalMetric:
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
        if x.ndim!=2 or x.shape[1]!=D or not np.isfinite(x).all():raise ValueError('bounded query coordinates')
        c=x if context is None else np.asarray(context,dtype=np.float64)
        if c.shape!=x.shape or not np.isfinite(c).all():raise ValueError('compatible explicit context intervention')
        q=np.asarray(self.coefficients);p=partition(c)@q[D:].reshape(D,D)
        if (p<0).any():raise ValueError('nonnegative local penalty')
        return p
    def score(self,x,y,*,source_view,target_view,context=None):
        x,y=_matrix(x,y);D=self.dimension
        if (source_view,target_view)!=(self.source_view,self.target_view)or x.shape[1]!=D:raise ValueError('typed directed view mismatch')
        q=np.asarray(self.coefficients);return (self.penalty(x,context=context)@(y*y).T-2*(x*q[:D])@y.T)/D

def fit_partition_metric(x,y,g,*,source_view,target_view,reg=.01,maxiter=256,prepared=None):
    x,y=_matrix(x,y);D=x.shape[1]
    if type(source_view)is not str or type(target_view)is not str or not source_view or not target_view or source_view==target_view or not 1e-6<=reg<=10 or type(maxiter)is not int or not 1<=maxiter<=256:raise ValueError('bounded typed local fit')
    center=np.ones(D+D*D);fields=paired_inventory(x,y,g)if prepared is None else prepared;gates=partition(x)
    opt=minimize(partition_objective,center,args=(*fields,center,reg,gates),jac=True,method='L-BFGS-B',bounds=[(-8.,8.)]*D+[(0.,8.)]*(D*D),options={'maxiter':maxiter,'ftol':1e-10,'gtol':1e-7})
    if not np.isfinite(opt.x).all():raise ValueError('nonfinite orientation optimization')
    return PartitionLocalMetric(source_view,target_view,D,tuple(map(float,opt.x)),float(reg),int(opt.nit),bool(opt.success))
