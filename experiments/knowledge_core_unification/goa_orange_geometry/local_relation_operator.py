"""Temporary numerical relation transforms on explicitly supplied paired support."""
from dataclasses import dataclass
import numpy as np

def _matrix(x):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=64 or not len(a)or not np.isfinite(a).all()or np.max(np.abs(a))>1e3:raise ValueError('finite bounded 64D coordinates')
    return a
def _frozen(x):
    a=np.ascontiguousarray(x,dtype=np.float64)
    return np.frombuffer(a.tobytes(),dtype=np.float64).reshape(a.shape)
def _complex(a):return a[:,0::2]+1j*a[:,1::2]
def _real(a):
    x=np.empty((len(a),64));x[:,0::2]=a.real;x[:,1::2]=a.imag;return x

@dataclass(frozen=True,eq=False)
class LocalOperator:
    mode:str
    arrays:tuple
    def __post_init__(self):
        if self.mode not in ('raw','centroid','translation','weighted','dual','rotor','complex','orthogonal','affine','full'):raise ValueError('explicit known numerical operator')
        object.__setattr__(self,'arrays',tuple(_frozen(a)for a in self.arrays))
    @property
    def numeric_nbytes(self):return sum(a.nbytes for a in self.arrays)
    def predict(self,q):
        q=_matrix(q);a=self.arrays
        if self.mode=='raw':return q.copy()
        if self.mode=='centroid':return np.broadcast_to(a[0],q.shape).copy()
        if self.mode=='translation':return q+a[0]
        if self.mode=='weighted':
            x,d,temp=a;logit=(q@x.T)/float(temp[0]);w=np.exp(logit-logit.max(-1,keepdims=True));return q+(w/w.sum(-1,keepdims=True))@d
        if self.mode=='dual':
            xc,alpha,xm,dm=a;return q+dm+((q-xm)@xc.T)@alpha
        if self.mode=='rotor':return _real(_complex(q)*np.exp(1j*a[0]))
        if self.mode=='complex':return _real(_complex(q)*(a[0]+1j*a[1]))
        if self.mode in ('orthogonal','affine'):
            u,M,xm,dm=a;return q+dm+(((q-xm)@u)@(M-np.eye(len(M))))@u.T
        M,xm,ym=a;return (q-xm)@M+ym

def fit_local(x,y,mode,*,ridge=.1,rank=4,temp=.2):
    x,y=_matrix(x),_matrix(y)
    if x.shape!=y.shape or len(x)>8192:raise ValueError('bounded paired support')
    if not np.isfinite(ridge)or ridge<=0 or type(rank)is not int or rank not in (4,8)or not np.isfinite(temp)or temp<=0:raise ValueError('bounded explicit operator parameters')
    d=y-x;xm=x.mean(0);ym=y.mean(0);dm=d.mean(0);xc=x-xm;yc=y-ym
    if mode=='centroid':a=(ym,)
    elif mode=='translation':a=(dm,)
    elif mode=='weighted':a=(x,d,np.array([temp]))
    elif mode=='dual':
        alpha=np.linalg.solve(xc@xc.T+ridge*np.eye(len(x)),d-dm);a=(xc,alpha,xm,dm)
    elif mode=='rotor':
        z=_complex(x);w=_complex(y);cross=np.sum(np.conj(z)*w,axis=0);theta=np.angle(cross)
        # No information in zero-energy planes; use exact identity.
        theta=np.where(np.abs(cross)>1e-12,theta,0.);a=(theta,)
    elif mode=='complex':
        z=_complex(x);w=_complex(y);co=(np.sum(np.conj(z)*w,axis=0)+ridge)/(np.sum(np.abs(z)**2,axis=0)+ridge);a=(co.real,co.imag)
    elif mode in ('orthogonal','affine'):
        _,sv,vt=np.linalg.svd(np.vstack((xc,yc)),full_matrices=False)
        if rank>len(sv)or sv[rank-1]<=1e-10:raise ValueError('insufficient observed support span')
        u=vt[:rank].T;xx=xc@u;yy=yc@u
        if mode=='orthogonal':
            l,_,rt=np.linalg.svd(xx.T@yy,full_matrices=False);M=l@rt
        else:M=np.linalg.solve(xx.T@xx+ridge*np.eye(rank),xx.T@yy+ridge*np.eye(rank))
        a=(u,M,xm,dm)
    elif mode=='full':
        M=np.linalg.solve(xc.T@xc+ridge*np.eye(64),xc.T@yc+ridge*np.eye(64));a=(M,xm,ym)
    else:raise ValueError('unknown relation mode')
    return LocalOperator(mode,a)

def rank_scores(prediction,candidates):
    q=_matrix(prediction);c=np.asarray(candidates,dtype=np.float64)
    if c.ndim!=3 or c.shape[0]!=len(q)or c.shape[2]!=64 or not np.isfinite(c).all():raise ValueError('explicit candidate inventory')
    q=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)
    return np.einsum('nd,nkd->nk',q,c)
