"""Positive-only local lexical covariance geometry with compact Woodbury precision."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np
from .predictive_geometry_uncertainty import group_weights

DIM=128
RANKS=(0,1,2,3,4,7)
RIDGES=(.01,.1,1.,10.)
BUDGETS=(2048,4096,8192)
MODES=('diag','pca_cov','pca_corr','random','fa_em')
MAXITER=400
TOL=1e-8

def residual_covariance(source,target,groups):
    x=np.asarray(source,float);y=np.asarray(target,float);g=np.asarray(groups)
    if x.ndim!=2 or x.shape!=y.shape or x.shape[1]!=DIM or g.shape!=(len(x),)or not len(x)or not np.isfinite(x).all()or not np.isfinite(y).all():raise ValueError('explicit positive lexical128 pairs')
    d=x-y;C=d.T@(group_weights(g)[:,None]*d);return (C+C.T)*.5

def _matrix(C):
    a=np.asarray(C,float)
    if a.shape!=(DIM,DIM)or not np.isfinite(a).all()or np.max(abs(a-a.T))>1e-10 or np.min(np.linalg.eigvalsh(a))< -1e-10:raise ValueError('symmetric positive covariance')
    return (a+a.T)*.5

def regularized(C,lam):
    C=_matrix(C)
    if lam not in RIDGES:raise ValueError('predeclared shrinkage')
    scale=max(float(np.trace(C)/DIM),1e-12);floor=lam*scale
    return C+floor*np.eye(DIM),floor

def objective(D,U,C):
    """Gaussian positive residual objective, no ranking labels."""
    inv=1/np.asarray(D,float);V=U*inv[:,None]
    A=np.eye(U.shape[1])+U.T@V
    ld=np.sum(np.log(D));tr=float(inv@np.diag(C))
    if U.shape[1]:
        sign,loga=np.linalg.slogdet(A)
        if sign<=0:raise ValueError('positive correction')
        ld+=loga;tr-=np.trace(np.linalg.solve(A,V.T@C@V))
    return float((ld+tr)/DIM)

def initial(S,rank,mode,floor,seed):
    if rank==0:return np.maximum(np.diag(S),floor),np.empty((DIM,0))
    if mode=='pca_corr':
        d=np.maximum(np.diag(S),floor);z=np.sqrt(d);R=S/z[:,None]/z[None,:]
        ev,V=np.linalg.eigh((R+R.T)*.5);U=z[:,None]*V[:,-rank:]*np.sqrt(np.maximum(ev[-rank:]-1.,0.))[None,:]
    elif mode=='pca_cov':
        ev,V=np.linalg.eigh(S);base=max(float(np.mean(ev[:-rank])),floor)
        U=V[:,-rank:]*np.sqrt(np.maximum(ev[-rank:]-base,0.))[None,:]
    elif mode=='random':
        Q=np.linalg.qr(np.random.default_rng(seed).normal(size=(DIM,max(RANKS))),mode='reduced')[0][:,:rank]
        ev=np.sum(Q*(S@Q),axis=0);base=max(float((np.trace(S)-ev.sum())/(DIM-rank)),floor)
        U=Q*np.sqrt(np.maximum(ev-base,0.))[None,:]
    else:raise ValueError('fixed covariance basis')
    D=np.maximum(np.diag(S)-np.sum(U*U,axis=1),floor)
    return D,U

def em_fit(S,rank,floor,seed):
    D,U=initial(S,rank,'pca_corr',floor,seed)
    start=objective(D,U,S);best=start;bestD=D.copy();bestU=U.copy();history=[start];converged=False;status='maxiter'
    for i in range(1,MAXITER+1):
        inv=1/D;V=U*inv[:,None];A=np.eye(rank)+U.T@V
        Ai=np.linalg.solve(A,np.eye(rank));beta=Ai@V.T
        SB=S@beta.T;Ezz=Ai+beta@SB
        unew=np.linalg.solve(Ezz,SB.T).T
        dnew=np.maximum(np.diag(S)-np.sum(unew*SB,axis=1),floor)
        D,U=dnew,unew
        if i%5==0 or i==MAXITER:
            obj=objective(D,U,S);prev=history[-1];history.append(obj)
            if obj<best:best=obj;bestD=D.copy();bestU=U.copy()
            if obj>prev+1e-9:status='nonmonotone';break
            if prev-obj<=TOL:converged=True;status='converged';break
    return bestD,bestU,dict(converged=converged,status=status,iterations=i,regularized_start_objective=start,regularized_best_objective=best,history=history)

@dataclass(frozen=True)
class Precision:
    mode:str
    scale:np.ndarray
    correction:np.ndarray
    def __post_init__(self):
        a=np.array(self.scale,float,copy=True);b=np.array(self.correction,float,copy=True)
        if a.shape!=(DIM,)or b.ndim!=2 or b.shape[0]!=DIM or b.shape[1]not in RANKS or not np.isfinite(a).all()or not np.isfinite(b).all()or (a<=0).any():raise ValueError('compact positive precision')
        if b.shape[1] and np.linalg.norm(b,2)>=1:raise ValueError('nonpositive Woodbury correction')
        a.flags.writeable=False;b.flags.writeable=False
        object.__setattr__(self,'scale',a);object.__setattr__(self,'correction',b)
    @property
    def rank(self):return self.correction.shape[1]
    @property
    def nbytes(self):return self.scale.nbytes+self.correction.nbytes
    @property
    def digest(self):
        h=hashlib.sha256(b'GEO34:positive-covariance:v1\0'+self.mode.encode())
        for x in (self.scale,self.correction):
            a=np.ascontiguousarray(x,dtype='<f8');h.update(str(a.shape).encode()+b'\0');h.update(a.tobytes())
        return h.hexdigest()
    def prepare(self,x):
        a=np.asarray(x,float)*self.scale
        return a,a@self.correction
    def distance(self,d):
        a,b=self.prepare(d);base=np.sum(a*a,axis=-1);corr=np.sum(b*b,axis=-1)
        z=base-corr
        if np.any(z< -1e-10*np.maximum(1.,base)):raise AssertionError('negative positive precision')
        return np.maximum(z,0.)
    def dense(self):
        return (np.eye(DIM)-self.correction@self.correction.T)*self.scale[:,None]*self.scale[None,:]

def prepared(D,U,mode):
    s=1/np.sqrt(D);v=s[:,None]*U
    if U.shape[1]:
        e,Q=np.linalg.eigh(np.eye(U.shape[1])+v.T@v);B=(v@Q)/np.sqrt(e)[None,:]
    else:B=v
    return Precision(mode,s,B)

def fit_covariance(C,mode,rank,lam,seed=1):
    S,floor=regularized(C,lam)
    if mode not in MODES or rank not in RANKS or (mode=='diag')!=(rank==0):raise ValueError('fixed covariance mode/rank')
    if mode=='fa_em':D,U,status=em_fit(S,rank,floor,seed)
    else:
        D,U=initial(S,rank,mode,floor,seed);status=dict(converged=True,status='closed_form',iterations=0)
    model=prepared(D,U,mode)
    status.update(regularized_objective=objective(D,U,S),empirical_objective=objective(D,U,C),floor=floor,diagonal_min=float(np.min(D)),correction_norm=float(np.linalg.norm(model.correction,2))if rank else 0.,
      covariance_relative_frobenius_error=float(np.linalg.norm(np.diag(D)+U@U.T-S,'fro')/np.linalg.norm(S,'fro')))
    return model,status

def full_precision(C,lam):
    S,floor=regularized(C,lam);e,U=np.linalg.eigh(S);p=U/np.sqrt(e)[None,:]
    return p,dict(regularized_objective=float((np.log(e).sum()+DIM)/DIM),empirical_objective=float((np.log(e).sum()+np.trace(p.T@C@p))/DIM),floor=floor)

def score_prepared(prep,qix,cix,chunk=128):
    a,b=prep;out=[]
    for i in range(0,len(qix),chunk):
        x=a[qix[i:i+chunk]];y=a[cix[i:i+chunk]]
        v=np.sum((x[:,None]-y)**2,axis=2)
        if b.shape[1]:
            x=b[qix[i:i+chunk]];y=b[cix[i:i+chunk]];corr=np.sum((x[:,None]-y)**2,axis=2)
            z=v-corr
        else:z=v
        if np.any(z< -1e-10*np.maximum(1.,v)):raise AssertionError('negative prepared positive metric')
        out.append(-np.maximum(z,0.))
    return np.concatenate(out)

def dense_score(table,qix,cix,chunk=128,cosine=False):
    out=[]
    for i in range(0,len(qix),chunk):
        a=table[qix[i:i+chunk]];b=table[cix[i:i+chunk]]
        out.append(np.einsum('nd,nkd->nk',a,b)if cosine else -np.sum((a[:,None]-b)**2,axis=2))
    return np.concatenate(out)
