"""Small bounded source-gated affine maps; same-budget static controls."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .predictive_geometry_uncertainty import group_weights
from .source_observation_value import weighted_quantile

RIDGES=(.002,.02,.2,2.)
FLOOR=.05
TINY=1e-8


def source_energy(x):
    a=np.asarray(x,float)
    if a.ndim!=2 or a.shape[1]!=12 or not np.isfinite(a).all():raise ValueError("two observed 6D slots")
    return .5*(a[:,3]+a[:,9])


@dataclass(frozen=True)
class Gate:
    q:float
    h:float

    def __post_init__(self):
        if not np.isfinite(self.q)or not np.isfinite(self.h)or self.h<=0:raise ValueError("finite gate")

    def __call__(self,x):
        z=np.clip((source_energy(x)-self.q)/self.h,-60,60)
        return 1/(1+np.exp(-z))


def fit_gate(x,g):
    w=group_weights(g);s=source_energy(x)
    q=weighted_quantile(s,w,.5);lo=weighted_quantile(s,w,.25);hi=weighted_quantile(s,w,.75)
    return Gate(q,max(.05,.5*(hi-lo)))


def normalizers(x,y,g):
    w=group_weights(g);mx=w@x;my=w@y
    sx=np.maximum(np.sqrt(w@((x-mx)**2)),FLOOR);sy=np.maximum(np.sqrt(w@((y-my)**2)),FLOOR)
    return mx,sx,my,sy


def squash(a):
    s=np.sqrt(1+np.dot(a,a));return a/s


def squash_grad(a,g):
    s=np.sqrt(1+np.dot(a,a));return g/s-a*np.dot(a,g)/s**3


def unsquash(a):
    return a/np.sqrt(1-np.dot(a,a))


def reduced_rank(z,v,w,ridge,rank):
    """Exact minimizer of weighted centered squared loss plus Frobenius ridge."""
    A=(z*w[:,None]).T@z+ridge*np.eye(z.shape[1]);C=(z*w[:,None]).T@v
    val,vec=np.linalg.eigh(A);inv=(vec*(1/np.sqrt(val))[None,:])@vec.T
    U,s,V=np.linalg.svd(inv@C,full_matrices=False)
    root=np.sqrt(s[:rank]);return (inv@U[:,:rank])*root[None,:],root[:,None]*V[:rank,:]


def unpack(theta):
    return theta[:24].reshape(12,2),theta[24:36].reshape(2,6),theta[36:48],theta[48:54],theta[54:66],theta[66:72],theta[72:]


def local_objective(theta,z,v,w,alpha,ridge):
    U,V,a,b,c,d,intercept=unpack(theta);u0,v0=squash(a),squash(b);u1,v1=squash(c),squash(d)
    W=U@V;g0=1-alpha;g1=alpha;p0=z@u0;p1=z@u1
    pred=z@W+(g0*p0)[:,None]*v0+(g1*p1)[:,None]*v1+intercept
    E=pred-v;G=2*w[:,None]*E
    penalty=np.sum(W*W)+np.dot(u0,u0)*np.dot(v0,v0)+np.dot(u1,u1)*np.dot(v1,v1)+np.dot(intercept,intercept)
    obj=float(np.sum(w[:,None]*E*E)+ridge*penalty+TINY*np.dot(theta[:-6],theta[:-6]))
    dW=z.T@G+2*ridge*W
    dU=dW@V.T;dV=U.T@dW
    du0=z.T@(g0*(G@v0))+2*ridge*np.dot(v0,v0)*u0
    dv0=(g0*p0)@G+2*ridge*np.dot(u0,u0)*v0
    du1=z.T@(g1*(G@v1))+2*ridge*np.dot(v1,v1)*u1
    dv1=(g1*p1)@G+2*ridge*np.dot(u1,u1)*v1
    db=G.sum(0)+2*ridge*intercept
    grad=np.r_[dU.ravel(),dV.ravel(),squash_grad(a,du0),squash_grad(b,dv0),squash_grad(c,du1),squash_grad(d,dv1),db]
    grad[:-6]+=2*TINY*theta[:-6]
    return obj,grad


def local_initial(z,v,w,alpha,ridge):
    U,V=reduced_rank(z,v,w,ridge,2);res=v-z@U@V;factors=[];prediction=z@U@V
    for g in (1-alpha,alpha):
        X=z*g[:,None];A=np.linalg.solve((X*w[:,None]).T@X+ridge*np.eye(12),(X*w[:,None]).T@res)
        left,s,right=np.linalg.svd(A,full_matrices=False);amp=np.sqrt(min(s[0],.64))
        u=left[:,0]*amp;vv=right[0]*amp
        factors.extend([unsquash(u),unsquash(vv)]);prediction+=(g*(z@u))[:,None]*vv
    intercept=w@(v-prediction)
    return np.r_[U.ravel(),V.ravel(),*factors,intercept]


@dataclass(frozen=True)
class Orientation:
    mode:str
    mx:np.ndarray
    sx:np.ndarray
    my:np.ndarray
    sy:np.ndarray
    maps:tuple
    b:np.ndarray
    gate:Gate

    def __post_init__(self):
        for k,shape in (('mx',(12,)),('sx',(12,)),('my',(6,)),('sy',(6,)),('b',(6,))):
            a=np.array(getattr(self,k),float,copy=True)
            if a.shape!=shape or not np.isfinite(a).all()or (k in ('sx','sy')and np.any(a<=0)):raise ValueError("finite orientation scales")
            a.flags.writeable=False;object.__setattr__(self,k,a)
        shapes={'local':((12,2),(2,6),(12,),(6,),(12,),(6,)),'static_rank4':((12,4),(4,6)),'global':((12,6),),'gated_role':((12,6),),'gated_energy':((12,6),),'piecewise':((24,6),)}
        expected=shapes[self.mode];m=tuple(np.array(x,float,copy=True)for x in self.maps)
        if tuple(x.shape for x in m)!=expected or not all(np.isfinite(x).all()for x in m):raise ValueError("map geometry shape")
        if self.mode=='local'and any(np.linalg.norm(x)>=1 for x in m[2:]):raise ValueError("bounded local factor")
        for a in m:a.flags.writeable=False
        object.__setattr__(self,'maps',m)

    @property
    def map_coefficients(self):return sum(a.size for a in self.maps)

    @property
    def nbytes(self):return self.map_coefficients*8+sum(getattr(self,k).nbytes for k in ('mx','sx','my','sy','b'))+16

    @property
    def residual_norms(self):
        return [float(np.linalg.norm(self.maps[i])*np.linalg.norm(self.maps[i+1])) for i in (2,4)] if self.mode=='local'else None

    def predict(self,x,ablation=None):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=12 or not np.isfinite(x).all():raise ValueError("observed role view only")
        z=(x-self.mx)/self.sx;a=self.gate(x)
        if self.mode=='local':
            U,V,u0,v0,u1,v1=self.maps
            pred=z@U@V
            if ablation=='reverse':a=1-a
            if ablation!='base':pred+=((1-a)*(z@u0))[:,None]*v0+(a*(z@u1))[:,None]*v1
        elif self.mode=='static_rank4':pred=z@self.maps[0]@self.maps[1]
        else:pred=features(z,a,self.mode)@self.maps[0]
        return (pred+self.b)*self.sy+self.my


def features(z,a,mode):
    if mode=='gated_role':return np.c_[z[:,:6]*(.5+a[:,None]),z[:,6:]*(1.5-a[:,None])]
    if mode=='gated_energy':return z*(.75+.5*a[:,None])
    if mode=='piecewise':return np.c_[z*(1-a[:,None]),z*a[:,None]]
    if mode=='global':return z
    raise ValueError("feature projection mode")


def fit_orientation(x,y,g,mode,ridge,seed=0):
    x=np.asarray(x,float);y=np.asarray(y,float);g=np.asarray(g)
    if x.shape!=(len(y),12)or y.ndim!=2 or y.shape[1]!=6 or g.shape!=(len(y),)or not np.isfinite(x).all()or not np.isfinite(y).all()or ridge<=0:raise ValueError("explicit matched role fit")
    mx,sx,my,sy=normalizers(x,y,g);z=(x-mx)/sx;v=(y-my)/sy;w=group_weights(g);gate=fit_gate(x,g);a=gate(x)
    if mode=='local':
        from scipy.optimize import minimize
        init=local_initial(z,v,w,a,ridge);rng=np.random.default_rng(seed)
        starts=[init,init+np.r_[rng.normal(size=72)*.04,np.zeros(6)]]
        results=[]
        for s in starts:
            res=minimize(local_objective,s,args=(z,v,w,a,ridge),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-10,'gtol':1e-7})
            results.append((float(res.fun),res))
        _,r=min(results,key=lambda t:t[0]);U,V,p,q,u,vv,b=unpack(r.x)
        maps=(U,V,squash(p),squash(q),squash(u),squash(vv))
        status=dict(converged=bool(r.success),objective=float(r.fun),iterations=int(r.nit),max_gradient=float(np.max(abs(r.jac))),
                    starts=[dict(objective=o,iterations=int(s.nit),converged=bool(s.success))for o,s in results])
    elif mode=='static_rank4':
        maps=reduced_rank(z,v,w,ridge,4);b=np.zeros(6);status=dict(converged=True,objective=None)
    else:
        F=features(z,a,mode);X=np.c_[F,np.ones(len(F))]
        A=np.linalg.solve((X*w[:,None]).T@X+ridge*np.eye(X.shape[1]),(X*w[:,None]).T@v)
        maps=(A[:-1],);b=A[-1];status=dict(converged=True,objective=None)
    result=Orientation(mode,mx,sx,my,sy,maps,b,gate)
    if mode!='piecewise'and result.map_coefficients!=72:raise AssertionError("equal map count")
    return result,status
