"""Detached measured age-associated consequence geometry, no causal/design claim."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,zipfile
from pathlib import Path
import numpy as np
from .predictive_geometry_uncertainty import group_weights

ARCHIVE_SHA='dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7'
XLS_SHA='710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4'
D=10
BANDWIDTHS=(.5,1.,2.,4.)
RIDGES=(.001,.01,.1,1.,10.)
METRICS=('euclidean','diag','rank1','hard','soft','full')
RAW=('constant','age_ridge','raw_ridge','quadratic_ridge','hard_ridge','soft_ridge','kernel_ridge')
REG=.01

@dataclass(frozen=True)
class Effects:
    x:np.ndarray
    delta:np.ndarray
    log_duration:np.ndarray
    age:np.ndarray
    recipe:np.ndarray
    bucket:np.ndarray
    anchor_count:np.ndarray
    endpoint_count:np.ndarray
    def __post_init__(self):
        n=len(self.delta)
        for k,shape,dtype in (('x',(n,D),float),('delta',(n,),float),('log_duration',(n,),float),('age',(n,),int),('recipe',(n,),int),('bucket',(n,),int),('anchor_count',(n,),int),('endpoint_count',(n,),int)):
            a=np.array(getattr(self,k),dtype,copy=True)
            if a.shape!=shape or not np.isfinite(a).all():raise ValueError('explicit observed age effects')
            a.flags.writeable=False;object.__setattr__(self,k,a)
        if not n or (self.log_duration<=0).any()or(self.anchor_count<=0).any()or(self.endpoint_count<=0).any():raise ValueError('observed earlier/later pair')
    @property
    def rate(self):return self.delta/self.log_duration
    @property
    def digest(self):
        h=hashlib.sha256(b'GEO36:observed-age-effects:v1\0'+XLS_SHA.encode())
        for k in ('x','delta','log_duration','age','recipe','bucket','anchor_count','endpoint_count'):
            a=np.ascontiguousarray(getattr(self,k));h.update(str(a.shape).encode()+b'\0');h.update(a.tobytes())
        return h.hexdigest()
    def subset(self,m):return Effects(*(getattr(self,k)[m]for k in ('x','delta','log_duration','age','recipe','bucket','anchor_count','endpoint_count')))

def load_effects(path):
    import xlrd
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ARCHIVE_SHA:raise ValueError('official archive changed')
    with zipfile.ZipFile(path)as z:
        data=z.read('Concrete_Data.xls');readme=z.read('Concrete_Readme.txt')
    if hashlib.sha256(data).hexdigest()!=XLS_SHA or b'determined from laboratory'not in readme:raise ValueError('source member changed')
    w=xlrd.open_workbook(file_contents=data).sheet_by_index(0)
    if w.nrows!=1031 or w.ncols!=9 or 'Age'not in w.cell_value(0,7)or 'strength'not in w.cell_value(0,8):raise ValueError('verified original columns')
    a=np.array([w.row_values(i)for i in range(1,w.nrows)],float)
    if not np.isfinite(a).all()or (a[:,:7]<0).any()or (a[:,7]<=0).any()or not np.all(a[:,7]==a[:,7].astype(int)):raise ValueError('valid measured recipe/age rows')
    groups={}
    for i,r in enumerate(a):groups.setdefault(tuple(r[:7]),{}).setdefault(int(r[7]),[]).append((i,float(r[8])))
    recipes=sorted(groups);bucket_keys=sorted({tuple(np.rint(np.asarray(k)/5.).astype(int))for k in recipes});bid={k:i for i,k in enumerate(bucket_keys)}
    rows=[];read_receipts=[]
    for i,k in enumerate(recipes):
        ages=groups[k];days=sorted(ages)
        if len(days)<2:continue
        aa=days[0];initial=float(np.mean([v for _,v in ages[aa]]));b=bid[tuple(np.rint(np.asarray(k)/5.).astype(int))]
        for age in days[1:]:
            yy=float(np.mean([v for _,v in ages[age]]));ratio=float(np.log(age/aa));x=np.r_[k,initial,np.log(aa),ratio]
            rows.append((x,yy-initial,ratio,age,i,b,len(ages[aa]),len(ages[age])))
            read_receipts.append((i,aa,age,[j for j,_ in ages[aa]],[j for j,_ in ages[age]]))
    eff=Effects(np.stack([r[0]for r in rows]),*(np.array([r[i]for r in rows])for i in range(1,8)))
    return eff,dict(raw_rows=len(a),exact_recipes=len(recipes),repeated_recipes=len(np.unique(eff.recipe)),coarse_buckets=len(np.unique(eff.bucket)),effects=len(rows),
      repeated_recipe_age_observations=int(sum(len(v)-1 for k in recipes for v in groups[k].values())),receipts=read_receipts)

def scaler(data):
    w=group_weights(data.bucket);m=w@data.x;s=np.sqrt(w@((data.x-m)**2));s=np.maximum(s,1e-8)
    ys=max(float(np.sqrt(w@((data.delta-w@data.delta)**2))),1e-8)
    return m,s,ys

def task_gate(age,mode):
    a=np.asarray(age,float)
    if mode in ('hard','hard_ridge'):return (a>28).astype(float)
    if mode in ('soft','soft_ridge'):return 1/(1+np.exp(-(np.log(a)-np.log(28))/np.log(2)))
    return np.zeros_like(a)

def nparams(mode):
    return {'euclidean':0,'diag':D,'rank1':2*D,'hard':2*D,'soft':2*D,'full':D*(D+1)//2}[mode]

def _chol(theta):
    r,c=np.tril_indices(D);L=np.zeros((D,D));L[r,c]=theta;ii=np.diag_indices(D);L[ii]=np.exp(L[ii]);return L

def distance(dx,d2,theta,mode,g):
    if mode=='euclidean':return d2.sum(2)
    if mode=='diag':return np.einsum('ijd,d->ij',d2,np.exp(theta))
    if mode in ('hard','soft'):
        w=np.exp((1-g[:,None])*theta[:D]+g[:,None]*theta[D:]);return np.einsum('ijd,id->ij',d2,w)
    if mode=='rank1':return np.einsum('ijd,d->ij',d2,np.exp(theta[:D]))+np.einsum('ijd,d->ij',dx,theta[D:])**2
    if mode=='full':return np.sum((dx@_chol(theta))**2,axis=2)
    raise ValueError('positive task metric')

def kernel(d2,h,allowed=None):
    s=-d2/(2*h*h)
    if allowed is not None:
        if not np.all(np.any(allowed,axis=1)):raise ValueError('independent source support missing')
        s=np.where(allowed,s,-np.inf)
    v=np.exp(s-s.max(1,keepdims=True));return v/v.sum(1,keepdims=True)

def metric_objective(theta,mode,g,dx,d2,allowed,bank_rate,qdelta,qduration,w,ys,h,reg=REG):
    d=distance(dx,d2,theta,mode,g);p=kernel(d,h,allowed);pred=p@bank_rate
    err=pred*qduration-qdelta;loss=float(w@(err*err)/(ys*ys))
    A=-(2*w*err*qduration/(ys*ys))[:,None]*p*(bank_rate[None,:]-pred[:,None])/(2*h*h)
    if mode=='diag':grad=np.einsum('ij,ijd->d',A,d2)*np.exp(theta)
    elif mode in ('hard','soft'):
        ww=np.exp((1-g[:,None])*theta[:D]+g[:,None]*theta[D:])
        z=np.einsum('ij,ijd->id',A,d2)*ww;grad=np.r_[(1-g)@z,g@z]
    elif mode=='rank1':
        dot=np.einsum('ijd,d->ij',dx,theta[D:]);grad=np.r_[np.einsum('ij,ijd->d',A,d2)*np.exp(theta[:D]),2*np.einsum('ij,ijd->d',A*dot,dx)]
    elif mode=='full':
        L=_chol(theta);flat=dx.reshape(-1,D);G=flat.T@(A.reshape(-1,1)*flat);dl=2*G@L
        r,c=np.tril_indices(D);grad=dl[r,c].copy();j=r==c;grad[j]*=L[r[j],c[j]]
    else:raise ValueError('trainable positive metric')
    loss+=reg*float(np.mean(theta*theta));grad+=2*reg*theta/len(theta)
    return loss,grad

def fit_metric(bankX,bankrate,bankgroup,qX,qdata,mode,h,ys,seed=1,initial=None,reg=REG):
    from scipy.optimize import minimize
    b=np.asarray(bankX,float);q=np.asarray(qX,float);bg=np.asarray(bankgroup)
    if b.ndim!=2 or q.ndim!=2 or b.shape[1]!=D or q.shape[1]!=D or len(q)!=len(qdata.delta)or bg.shape!=(len(b),):raise ValueError('explicit bank/query inventory')
    if mode=='euclidean':return np.empty(0),dict(converged=True,iterations=0,objective=None)
    dx=q[:,None]-b[None,:];d2=dx*dx;allowed=qdata.bucket[:,None]!=bg[None,:];g=task_gate(qdata.age,mode);w=group_weights(qdata.bucket)
    lim=np.log(4);bounds=[(-lim,lim)]*nparams(mode)
    if mode=='rank1':bounds=[(-lim,lim)]*D+[(-1.,1.)]*D
    if mode=='full':bounds=[(-lim,lim)if i==j else(-1.,1.)for i,j in zip(*np.tril_indices(D))]
    if initial is not None:starts=[np.asarray(initial,float)]
    elif mode=='rank1':
        rr=np.random.default_rng(seed).normal(size=D);rr/=np.linalg.norm(rr);starts=[np.r_[np.zeros(D),.2*rr],np.r_[np.zeros(D),np.ones(D)*.05]]
    else:starts=[np.zeros(nparams(mode))]
    rs=[]
    for x0 in starts:
        r=minimize(metric_objective,x0,args=(mode,g,dx,d2,allowed,np.asarray(bankrate),qdata.delta,qdata.log_duration,w,ys,h,reg),
            method='L-BFGS-B',jac=True,bounds=bounds,options={'maxiter':160,'ftol':1e-10,'gtol':1e-7})
        rs.append(r)
    r=min(rs,key=lambda r:r.fun)
    return r.x.copy(),dict(converged=bool(r.success),iterations=int(r.nit),objective=float(r.fun),gradient_max=float(np.max(abs(r.jac))),
       starts=[dict(converged=bool(z.success),iterations=int(z.nit),objective=float(z.fun))for z in rs])

def predict_metric(theta,mode,h,bankX,bankrate,qX,qdata):
    dx=qX[:,None]-bankX[None,:];d2=dx*dx;g=task_gate(qdata.age,mode)
    return (kernel(distance(dx,d2,theta,mode,g),h)@bankrate)*qdata.log_duration

def design(X,age,mode):
    z=np.asarray(X,float)
    if mode=='constant':return np.ones((len(z),1))
    if mode=='age_ridge':z=z[:,-3:]
    elif mode=='quadratic_ridge':
        i,j=np.triu_indices(D);z=np.c_[z,z[:,i]*z[:,j]]
    elif mode in ('hard_ridge','soft_ridge'):
        g=task_gate(age,mode);z=np.c_[z,z*g[:,None],g]
    elif mode!='raw_ridge':raise ValueError('raw design')
    return np.c_[np.ones(len(z)),z]

def fit_ridge(X,data,mode,lam):
    z=design(X,data.age,mode);w=group_weights(data.bucket)*data.log_duration**2;w/=w.sum()
    C=z.T@(w[:,None]*z);pen=np.eye(len(C))*lam;pen[0,0]=0
    return np.linalg.solve(C+pen,z.T@(w*data.rate))

def predict_ridge(coef,X,data,mode):
    return (design(X,data.age,mode)@coef)*data.log_duration

def fit_kernel_ridge(X,data,h,lam):
    dx=X[:,None]-X[None,:];K=np.exp(-np.sum(dx*dx,axis=2)/(2*h*h))
    w=group_weights(data.bucket)*data.log_duration**2;w/=w.mean()
    return np.linalg.solve(K+np.diag(lam/w),data.rate)

def predict_kernel_ridge(alpha,h,bankX,qX,qdata):
    dx=qX[:,None]-bankX[None,:];K=np.exp(-np.sum(dx*dx,axis=2)/(2*h*h));return (K@alpha)*qdata.log_duration
