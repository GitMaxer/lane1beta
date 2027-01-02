"""Bounded source-only fractional-power spectral orientation, exact finite kernel."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .predictive_geometry_uncertainty import group_weights

BANDWIDTHS=(.5,1.,2.,4.)
REG=.02
DIMS=(64,256)


def bank(kind,m,seed):
    if m not in (32,128):raise ValueError("fixed real feature budget")
    if kind=='random':return np.random.default_rng(seed).normal(size=(128,6))[:m].copy()
    if kind=='halton':
        from scipy.special import ndtri
        primes=(2,3,5,7,11,13)
        def radical(n,b):
            s=0.;f=1./b
            while n:
                s+=(n%b)*f;n//=b;f/=b
            return s
        return ndtri(np.array([[radical(i,b)for b in primes]for i in range(1,m+1)]))
    if kind=='harmonic':
        dirs=list(np.eye(6))
        for gap in (1,2,3,4,5):
            for i in range(6-gap):
                j=i+gap
                for sign in (-1,1):dirs.append((np.eye(6)[i]+sign*np.eye(6)[j])/np.sqrt(2))
        radii=np.sqrt(6)*np.array([.7,1.,1.3,1.6])
        return np.stack([dirs[i%len(dirs)]*radii[(i//len(dirs)+i)%4]for i in range(m)])
    raise ValueError("known fixed spectral bank")


def squash(a):
    s=np.sqrt(1+np.dot(a,a));return a/s


def transform(omega,v,h):
    return (omega+(omega@v)[:,None]*v[None,:])/h


def finite_distance(delta,omega):
    d=np.asarray(delta,float)
    if d.ndim!=2 or d.shape[1]!=6 or not np.isfinite(d).all():raise ValueError("finite role displacement")
    phase=d@omega.T
    return 4*np.mean(np.sin(.5*phase)**2,axis=1)


def feature(x,omega):
    a=np.asarray(x,float);p=a@omega.T
    return np.concatenate([np.cos(p),np.sin(p)],1)/np.sqrt(len(omega))


def gaussian_distance(delta,v,h):
    d=np.asarray(delta,float)
    if d.ndim!=2 or d.shape[1]!=6 or not np.isfinite(d).all():raise ValueError("finite role displacement")
    z=(d+(d@v)[:,None]*v[None,:])/h
    return -2*np.expm1(-.5*np.sum(z*z,1))


def distance_gradient(delta,omega,v,h):
    d=np.asarray(delta,float);dv=d@v;ov=omega@v;z=(d@omega.T+dv[:,None]*ov[None,:])/h
    dis=4*np.mean(np.sin(.5*z)**2,1);s=np.sin(z)
    grad_v=(2/(len(omega)*h))*(dv[:,None]*(s@omega)+(s@ov)[:,None]*d)
    grad_b=-2*np.mean(s*z,1)
    return dis,grad_v,grad_b


def spectral_objective(theta,n,f,w,omega,h0):
    a=np.asarray(theta[:6]);beta=float(theta[6]);v=squash(a);h=h0*np.exp(beta)
    dn,gn,bn=distance_gradient(n,omega,v,h);df,gf,bf=distance_gradient(f,omega,v,h)
    S=df+dn+1e-8;D=df-dn;m=D/S
    gv=((gf-gn)*S[:,None]-D[:,None]*(gf+gn))/S[:,None]**2
    gb=((bf-bn)*S-D*(bf+bn))/S**2
    p=-w*np.exp(-np.logaddexp(0,m));grad_v=p@gv+2*REG*v/6
    scale=np.sqrt(1+np.dot(a,a));grad=grad_v/scale-a*np.dot(a,grad_v)/scale**3
    return float(w@np.logaddexp(0,-m)+REG*(np.mean(v*v)+beta*beta)),np.r_[grad,p@gb+2*REG*beta]


def fit_adaptive(n,f,g,omega,h0,seed,orientation=True):
    from scipy.optimize import minimize
    w=group_weights(g);lim=np.log(2)
    if not orientation:
        def obj(beta):
            value,grad=spectral_objective(np.r_[np.zeros(6),beta],n,f,w,omega,h0)
            return value,grad[-1:]
        r=minimize(obj,np.zeros(1),jac=True,method='L-BFGS-B',bounds=[(-lim,lim)],options={'maxiter':500,'gtol':1e-8,'ftol':1e-11})
        return np.zeros(6),h0*np.exp(r.x[0]),dict(converged=bool(r.success),objective=float(r.fun),iterations=int(r.nit),beta=float(r.x[0]))
    den=np.maximum(np.sum(n*n+f*f,axis=1),1e-10)
    S=(f*(w/den)[:,None]).T@f-(n*(w/den)[:,None]).T@n
    _,eig=np.linalg.eigh(S);r=np.random.default_rng(seed).normal(size=6);r/=np.linalg.norm(r)
    starts=[np.r_[.5*eig[:,-1],0.],np.r_[.5*r,0.]]
    results=[minimize(spectral_objective,a,args=(n,f,w,omega,h0),jac=True,method='L-BFGS-B',bounds=[(None,None)]*6+[(-lim,lim)],options={'maxiter':500,'gtol':1e-8,'ftol':1e-11})for a in starts]
    r=min(results,key=lambda a:a.fun);v=squash(r.x[:6]);h=h0*np.exp(r.x[-1])
    return v,h,dict(converged=bool(r.success),objective=float(r.fun),iterations=int(r.nit),beta=float(r.x[-1]),orientation_norm=float(np.linalg.norm(v)),starts=[dict(converged=bool(x.success),objective=float(x.fun),iterations=int(x.nit))for x in results])


@dataclass(frozen=True)
class SpectralMetric:
    kind:str
    coeff:np.ndarray
    norm:float
    v:np.ndarray
    h:float

    def __post_init__(self):
        a=np.array(self.coeff,float,copy=True);v=np.array(self.v,float,copy=True)
        if v.shape!=(6,)or not np.isfinite(v).all()or np.linalg.norm(v)>1+1e-9 or not np.isfinite(self.h)or self.h<=0 or not np.isfinite(self.norm)or self.norm<=0:raise ValueError("positive bounded spectral state")
        if self.kind=='finite':
            if a.shape not in ((32,6),(128,6))or not np.isfinite(a).all():raise ValueError("fixed real feature budget")
        elif self.kind=='gaussian':
            if a.size:raise ValueError("exact kernel has no frequency bank")
        else:raise ValueError("spectral mode")
        a.flags.writeable=False;v.flags.writeable=False;object.__setattr__(self,'coeff',a);object.__setattr__(self,'v',v)

    @property
    def real_dims(self):return 2*len(self.coeff)if self.kind=='finite'else 0

    @property
    def prepared_nbytes(self):
        # Finite bank is fused; v/h only needed for training/reference.
        return self.coeff.nbytes+8 if self.kind=='finite'else self.v.nbytes+16

    @property
    def research_state_nbytes(self):return self.coeff.nbytes+self.v.nbytes+16

    def distance(self,d):
        r=finite_distance(d,self.coeff)if self.kind=='finite'else gaussian_distance(d,self.v,self.h)
        return r/self.norm


def metric(omega,v,h,kind,a,b,g):
    coeff=transform(omega,v,h)if kind=='finite'else np.empty((0,6))
    raw=SpectralMetric(kind,coeff,1.,v,h)
    norm=max(float(group_weights(g)@(.5*(raw.distance(a)+raw.distance(b)))),1e-10)
    return SpectralMetric(kind,coeff,norm,v,h)
