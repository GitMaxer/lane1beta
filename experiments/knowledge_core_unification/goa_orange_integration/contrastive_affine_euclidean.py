"""Equal 2D coefficient directed-affine Euclidean rank control."""
from dataclasses import dataclass,field
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

def _matrix(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if x.ndim!=2 or y.ndim!=2 or x.shape[1]!=y.shape[1]or not 1<=x.shape[1]<=256 or not len(x)or not len(y)or not np.isfinite(x).all()or not np.isfinite(y).all():
        raise ValueError('bounded compatible real coordinates')
    return x,y

def affine_dataset(x,y,g):
    x,y=_matrix(x,y);g=np.asarray(g)
    if len(x)!=len(y)or g.shape!=(len(x),)or len(set(g))<2:raise ValueError('paired actual group inventory')
    sizes={i:np.count_nonzero(g==i)for i in set(g)}
    if max(sizes.values())>256:raise ValueError('bounded candidate inventory')
    D=x.shape[1];F=np.zeros((len(x),max(sizes.values()),2*D));offset=np.zeros(F.shape[:2]);mask=np.zeros(F.shape[:2],bool);t=np.empty(len(x),int);w=np.empty(len(x))
    for group,n in sizes.items():
        ids=np.flatnonzero(g==group);v=y[ids]
        a=-2*x[ids,None,:]*v[None,:,:]/D;b=np.broadcast_to(-2*v[None,:,:]/D,a.shape)
        F[ids,:n]=np.concatenate((a,b),axis=-1);offset[ids,:n]=np.mean(v**2,axis=-1)[None,:]
        mask[ids,:n]=True;t[ids]=np.arange(n);w[ids]=1/(len(sizes)*n)
    return F,offset,mask,t,w

def affine_objective(theta,F,offset,mask,t,w,center,reg):
    s=F@theta+offset;logits=np.where(mask,-s,-np.inf);logZ=logsumexp(logits,axis=1)
    probs=np.exp(logits-logZ[:,None]);pos=F[np.arange(len(t)),t];delta=theta-center
    loss=float(w@(s[np.arange(len(t)),t]+logZ)+reg*np.mean(delta**2))
    grad=w@(pos-np.einsum('ij,ijk->ik',probs,F))+2*reg*delta/len(theta)
    return loss,grad

@dataclass(frozen=True)
class AffineEuclideanControl:
    source_view:str
    target_view:str
    scale:tuple
    shift:tuple
    regularization:float
    steps:int
    converged:bool
    method:str
    execution_permitted:bool=field(default=False,init=False)
    @property
    def model_bytes(self):return 8*(len(self.scale)+len(self.shift))
    def score(self,x,y,*,source_view,target_view):
        x,y=_matrix(x,y)
        if (source_view,target_view)!=(self.source_view,self.target_view)or x.shape[1]!=len(self.scale):raise ValueError('typed directed view mismatch')
        z=x*np.asarray(self.scale)+np.asarray(self.shift)
        return np.mean((z[:,None,:]-y[None,:,:])**2,axis=-1)

def fit_affine_euclidean(x,y,g,*,source_view,target_view,reg=.01,maxiter=96,method='contrastive',prepared=None):
    x,y=_matrix(x,y);g=np.asarray(g);D=x.shape[1]
    if (type(source_view)is not str or type(target_view)is not str or not source_view or not target_view or source_view==target_view or not 1e-6<=reg<=10 or
        type(maxiter)is not int or not 1<=maxiter<=256 or method not in ('contrastive','ridge')or len(x)!=len(y)or g.shape!=(len(x),)or len(set(g))<2):
        raise ValueError('bounded typed affine fit')
    if method=='contrastive':
        center=np.r_[np.ones(D),np.zeros(D)];fields=affine_dataset(x,y,g)if prepared is None else prepared
        opt=minimize(affine_objective,center,args=(*fields,center,reg),jac=True,method='L-BFGS-B',bounds=[(-8.,8.)]*(2*D),options={'maxiter':maxiter,'ftol':1e-10,'gtol':1e-7})
        if not np.isfinite(opt.x).all():raise ValueError('nonfinite affine fit')
        a,b=opt.x[:D],opt.x[D:];steps=int(opt.nit);ok=bool(opt.success)
    else:
        w=np.array([1/np.count_nonzero(g==i)for i in g]);w/=w.sum();mx=w@x;my=w@y
        u=x-mx;v=y-my;a=np.clip((w@(u*v)+reg)/(w@(u*u)+reg),-8.,8.);b=np.clip(my-a*mx,-8.,8.);steps=1;ok=True
    return AffineEuclideanControl(source_view,target_view,tuple(map(float,a)),tuple(map(float,b)),float(reg),steps,ok,method)
