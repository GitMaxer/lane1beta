"""Local relative-order metric, inspired by LMNN (not its algorithm).
Positive context weights on an orthogonal local frame plus residual train on
source-group-weighted observed triplet preferences, not absolute magnitudes.
"""
from dataclasses import dataclass,field
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

@dataclass(frozen=True,eq=False)
class RelativeBatch:
    near:np.ndarray
    far:np.ndarray
    context:np.ndarray
    groups:tuple
    version:str
    def __post_init__(self):
        raw=np.asarray(self.context)
        if raw.dtype.kind not in 'iu' or raw.dtype.kind=='b':raise ValueError('integer context IDs required')
        a,b,c=np.array(self.near,dtype=float),np.array(self.far,dtype=float),np.array(raw,dtype=int)
        if a.ndim!=2 or len(a)==0 or b.shape!=a.shape or c.shape!=(len(a),)or len(self.groups)!=len(a)or not np.isfinite(a).all()or not np.isfinite(b).all()or np.any(c<0)or not self.version or not all(type(g)is str and g for g in self.groups):
            raise ValueError('finite source-grouped paired displacements')
        object.__setattr__(self,'groups',tuple(self.groups))
        for k,v in (('near',a),('far',b),('context',c)):
            v.flags.writeable=False;object.__setattr__(self,k,v)
    @property
    def weights(self):
        _,i,n=np.unique(self.groups,return_inverse=True,return_counts=True)
        return 1./n[i]

def fit_frame(batch,rank,method,seed):
    a,b=batch.near,batch.far;d=a.shape[1]
    if not 1<=rank<d:raise ValueError('bounded rank')
    norm=np.maximum(np.sum(a*a+b*b,axis=1),1e-12);w=batch.weights/norm
    if method=='random':u=np.linalg.qr(np.random.default_rng(seed).normal(size=(d,rank)))[0]
    else:
        if method=='pca':mat=a.T@(w[:,None]*a)+b.T@(w[:,None]*b)
        elif method in ('relative','shuffled'):
            if method=='shuffled':w=w*np.random.default_rng(seed+17).choice((-1.,1.),len(w))
            forms=[]
            for j in sorted(set(batch.context)):
                take=batch.context==j;z=w[take,None];x=a[take];y=b[take]
                h=y.T@(z*y)-x.T@(z*x);h-=np.trace(h)/d*np.eye(d);forms.append(h)
            mat=sum(h@h/max(np.sum(h*h),1e-12)for h in forms)
        else:raise ValueError('unknown orientation')
        _,v=np.linalg.eigh((mat+mat.T)/2);u=v[:,-rank:]
        if method in ('relative','shuffled'):
            from ..goa_orange_geometry.learned_orientation import _joint_orientation
            u,_,_=_joint_orientation(u,np.stack(forms))
    return u*np.where(u[np.argmax(abs(u),axis=0),np.arange(rank)]<0,-1.,1.)

@dataclass(frozen=True,eq=False)
class RelativeMetric:
    frame:np.ndarray
    weights:np.ndarray
    version:str
    method:str
    execution_permitted:bool=field(default=False,init=False)
    def __post_init__(self):
        u=np.array(self.frame,dtype=float);w=np.array(self.weights,dtype=float)
        if u.ndim!=2 or len(u)==0 or u.shape[1]>=u.shape[0] or w.ndim!=2 or len(w)==0 or self.method not in ('euclid','diagonal','random','pca','shuffled','relative') or not isinstance(self.version,str) or not self.version or not np.isfinite(u).all()or not np.isfinite(w).all()or np.any(w<=0):raise ValueError('finite positive local metric required')
        expected=len(u)if self.method=='diagonal'else u.shape[1]+1
        if w.shape[1]!=expected or ((self.method in ('diagonal','euclid'))!=(u.shape[1]==0)) or not np.allclose(u.T@u,np.eye(u.shape[1]),rtol=0,atol=2e-10):raise ValueError('orthonormal local frame and matching weights')
        u.flags.writeable=False;w.flags.writeable=False;object.__setattr__(self,'frame',u);object.__setattr__(self,'weights',w)
    @property
    def numeric_nbytes(self):
        return self.frame.nbytes+self.weights.nbytes
    @classmethod
    def fit(cls,batch,rank,method,*,seed=0,ridge=.02):
        d=batch.near.shape[1]
        if method in ('euclid','diagonal'):u=np.empty((d,0))
        else:u=fit_frame(batch,rank,method,seed)
        z=_design(batch,u,method);ws=[]
        for j in range(int(batch.context.max())+1):
            t=batch.context==j
            if len(set(np.asarray(batch.groups)[t]))<2:raise ValueError('independent context groups required')
            x=z[t];w=batch.weights[t];w=w/w.sum()
            if method=='euclid':v=np.ones(1)
            else:
                def obj(v):
                    s=x@v
                    return float(w@np.logaddexp(0,-s)+ridge*np.mean((v-1)**2)), -(x.T@(w*expit(-s)))+2*ridge*(v-1)/len(v)
                r=minimize(obj,np.ones(z.shape[1]),method='L-BFGS-B',jac=True,bounds=[(.01,32.)]*z.shape[1])
                if not r.success:raise RuntimeError('relative optimizer did not converge')
                v=r.x
            ws.append(v)
        w=np.asarray(ws);u.flags.writeable=False;w.flags.writeable=False
        return cls(u,w,batch.version,method)
    def squared_distance(self,left,right,shares,*,source_version):
        if source_version!=self.version:raise ValueError('foreign source version')
        a=np.asarray(left,dtype=float);b=np.asarray(right,dtype=float);c=np.asarray(shares,dtype=float)
        if a.ndim!=2 or b.shape!=a.shape or a.shape[1]!=len(self.frame) or c.shape!=(len(a),len(self.weights)) or not all(np.isfinite(v).all()for v in (a,b,c))or np.any(c<0)or not np.allclose(c.sum(1),1.,rtol=0,atol=2e-12):raise ValueError('finite chart with convex context shares required')
        d=a-b;norm=np.sum(d*d,axis=1)
        if self.method=='diagonal':z=d*d
        elif self.method=='euclid':z=norm[:,None]
        else:
            p=d@self.frame;perp=d-p@self.frame.T;z=np.c_[p*p,np.sum(perp*perp,axis=1)]
        return np.sum(z*(c@self.weights),axis=1)
    def margin(self,batch):
        if batch.version!=self.version or max(batch.context)>=len(self.weights):raise ValueError('foreign source/context')
        return np.sum(_design(batch,self.frame,self.method)*self.weights[batch.context],axis=1)

def _design(batch,u,method):
    a,b=batch.near,batch.far
    an=np.sum(a*a,axis=1);bn=np.sum(b*b,axis=1);inv=1./np.maximum(an+bn,1e-12)
    if method=='diagonal':return (b*b-a*a)*inv[:,None]
    if u.shape[1]==0:return ((bn-an)*inv)[:,None]
    p=(a@u)**2;q=(b@u)**2;diff=q-p
    if u.shape[1]<u.shape[0]:diff=np.c_[diff,(bn-an)-np.sum(diff,axis=1)]
    return diff*inv[:,None]
