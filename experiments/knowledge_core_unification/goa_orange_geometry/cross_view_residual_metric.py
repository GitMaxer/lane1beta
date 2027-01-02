"""Small bounded source-only relation metric, other observed-role teacher."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np
from .predictive_geometry_uncertainty import group_weights
from .cross_role_metric import _svec,_smat,_objective,_project

RIDGES=(.002,.02,.2)
MODES=('euclidean','raw_euclidean','whitened','random_rank1','pca_rank1','diagonal','full_psd','learned_rank1')


@dataclass(frozen=True)
class ObservedPair:
    values:np.ndarray
    actors:np.ndarray
    activities:np.ndarray
    starts:np.ndarray
    target:int

    def __post_init__(self):
        roles=self.roles;n=len(self.actors)
        if self.target not in (0,1,2):raise ValueError("explicit withheld role")
        for k,shape,dtype in (('values',(n,2,6),float),('actors',(n,),np.int64),('activities',(n,),np.int64),('starts',(n,),float)):
            v=np.array(getattr(self,k),dtype,copy=True)
            if v.shape!=shape or not np.isfinite(v).all():raise ValueError("only observed current pair")
            v.flags.writeable=False;object.__setattr__(self,k,v)

    @property
    def roles(self):return tuple(j for j in (0,1,2)if j!=self.target)

    @property
    def digest(self):
        h=hashlib.sha256(f'GEO27:observed-role-pair:v1:{self.target}'.encode())
        for k in ('values','actors','activities','starts'):
            v=np.ascontiguousarray(getattr(self,k),dtype='<i8'if k in ('actors','activities')else'<f8')
            h.update(k.encode());h.update(str(v.shape).encode());h.update(v.tobytes())
        return h.hexdigest()


def observed_pair(current,actors,activities,starts,target):
    """No future array parameter; slice missing current before finite check."""
    roles=tuple(j for j in (0,1,2)if j!=target)
    c=np.asarray(current)
    if c.ndim!=3 or c.shape[1:]!=(3,6)or target not in (0,1,2):raise ValueError("explicit role inventory")
    return ObservedPair(c[:,roles,:],actors,activities,starts,target)


def source_scale(view):
    w=group_weights(view.actors);v=view.values;mean=np.einsum('n,nrd->rd',w,v)
    return np.maximum(np.sqrt(np.einsum('n,nrd->rd',w,(v-mean)**2)),.05)


def triplets(view,cap,seed):
    rows=[];g=[]
    for actor in np.unique(view.actors):
        ix=np.flatnonzero(view.actors==actor);r=np.random.default_rng(seed+int(actor)*1009);chosen=set()
        possible=len(ix)*(len(ix)-1)*(len(ix)-2)//2
        k=min(cap,possible)
        while len(chosen)<k:
            a,b,c=r.choice(ix,3,replace=False);chosen.add((int(a),min(int(b),int(c)),max(int(b),int(c))))
        rows.extend(sorted(chosen));g.extend([int(actor)]*k)
    return np.array(rows,int),np.array(g)


def deltas(view,T,scales):
    v=view.values/np.asarray(scales)[None,:,:];a,b,c=T.T
    return v[b]-v[a],v[c]-v[a]


def other_teacher(a,b,role):
    """Training teacher other observed role; target values cannot be passed."""
    q=1-role;d1=np.sum(a[:,q,:]**2,1);d2=np.sum(b[:,q,:]**2,1)
    valid=abs(d1-d2)>.05*(d1+d2)
    order=d2>d1
    n=np.where(order[:,None],a[:,role,:],b[:,role,:]);f=np.where(order[:,None],b[:,role,:],a[:,role,:])
    return n[valid],f[valid],valid


def teacher_digest(a,b,g):
    h=hashlib.sha256(b'GEO27:source-only-teacher:v1')
    for v in (a,b,g):h.update(np.asarray(v,dtype='<f8'if v.ndim==2 else'<i8').tobytes())
    return h.hexdigest()


def squash(a):
    s=np.sqrt(1+np.dot(a,a));return 2*a/s


def rank1_objective(a,n,f,w,ridge):
    v=squash(a);den=np.maximum(np.sum(n*n+f*f,axis=1),1e-10)
    p=n@v;q=f@v
    z=(np.sum(f*f-n*n,axis=1)+q*q-p*p)/den
    prob=-np.exp(-np.logaddexp(0,z))*w/den
    gv=2*(f.T@(prob*q)-n.T@(prob*p))+2*ridge*v/len(v)
    s=np.sqrt(1+np.dot(a,a));grad=2*(gv/s-a*np.dot(a,gv)/s**3)
    return float(w@np.logaddexp(0,-z)+ridge*np.mean(v*v)),grad


def fit_rank1(n,f,g,ridge,seed):
    from scipy.optimize import minimize
    w=group_weights(g);den=np.maximum(np.sum(n*n+f*f,axis=1),1e-10)
    S=(f*(w/den)[:,None]).T@f-(n*(w/den)[:,None]).T@n
    _,eig=np.linalg.eigh(S);r=np.random.default_rng(seed).normal(size=6);r/=np.linalg.norm(r)
    rr=[minimize(rank1_objective,a,args=(n,f,w,ridge),jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-12,'gtol':1e-8})for a in (eig[:,-1],r)]
    x=min(rr,key=lambda v:v.fun)
    return squash(x.x),dict(converged=bool(x.success),iterations=int(x.nit),objective=float(x.fun),max_gradient=float(np.max(abs(x.jac))),starts=[dict(converged=bool(q.success),objective=float(q.fun),iterations=int(q.nit))for q in rr])


def fixed_rank1(n,f,g,ridge,direction):
    from scipy.optimize import minimize_scalar
    w=group_weights(g);den=np.maximum(np.sum(n*n+f*f,axis=1),1e-10);v=np.asarray(direction,float);v=v/np.linalg.norm(v)
    base=np.sum(f*f-n*n,axis=1)/den;delta=((f@v)**2-(n@v)**2)/den
    def obj(gamma):return float(w@np.logaddexp(0,-(base+gamma*delta))+ridge*gamma/6)
    r=minimize_scalar(obj,bounds=(0,4),method='bounded',options={'xatol':1e-9})
    candidates=[(obj(0),0),(obj(4),4),(float(r.fun),float(r.x))];_,x=min(candidates)
    return np.sqrt(x)*v,dict(converged=bool(r.success),iterations=int(r.nit),objective=obj(x))


def fit_diagonal(n,f,g,ridge):
    from scipy.optimize import minimize
    den=np.maximum(np.sum(n*n+f*f,axis=1,keepdims=True),1e-10);z=(f*f-n*n)/den;w=group_weights(g)
    obj=_objective(z,w,np.ones(6),ridge)
    r=minimize(obj,np.ones(6),jac=True,method='L-BFGS-B',bounds=[(.01,128.)]*6,options={'maxiter':2000,'gtol':1e-8,'ftol':1e-12})
    return r.x,dict(converged=bool(r.success),iterations=int(r.nit),objective=float(r.fun))


def fit_psd(n,f,g,ridge):
    den=np.maximum(np.sum(n*n+f*f,axis=1,keepdims=True),1e-10)
    z=(_svec(f[:,:,None]*f[:,None,:])-_svec(n[:,:,None]*n[:,None,:]))/den
    w=group_weights(g);prior=_svec(np.eye(6));obj=_objective(z,w,prior,ridge);gram=z.T@(w[:,None]*z)
    L=max(.25*np.linalg.eigvalsh(gram)[-1]+2*ridge/len(prior),1e-10)
    x=prior.copy();y=x.copy();fx,gx=obj(x);a=1.;pg=np.inf;converged=False
    for i in range(1,2501):
        _,gy=obj(y);v=_project(y-gy/L,6);fv,gv=obj(v)
        if fv>fx+1e-13:y=x.copy();a=1.;v=_project(x-gx/L,6);fv,gv=obj(v)
        if i%10==0 or i==2500:
            pg=float(L*np.linalg.norm(v-_project(v-gv/L,6)))
            if pg<=2e-7:x=v;fx=fv;converged=True;break
        na=.5*(1+np.sqrt(1+4*a*a));y=v+((a-1)/na)*(v-x);x=v;fx=fv;gx=gv;a=na
    return x,dict(converged=converged,iterations=i,objective=float(fx),projected_residual=pg)


@dataclass(frozen=True)
class RoleMetric:
    mode:str
    coeff:np.ndarray
    norm:float

    def __post_init__(self):
        a=np.array(self.coeff,float,copy=True);shape={'euclidean':(0,),'raw_euclidean':(6,),'learned_rank1':(6,),'random_rank1':(6,),'pca_rank1':(6,),'diagonal':(6,),'full_psd':(21,),'whitened':(21,)}[self.mode]
        if a.shape!=shape or not np.isfinite(a).all()or not np.isfinite(self.norm)or self.norm<=0:raise ValueError("positive source metric")
        if self.mode in ('raw_euclidean','diagonal')and np.any(a<=0):raise ValueError("positive diagonal")
        if self.mode in ('full_psd','whitened')and np.linalg.eigvalsh(_smat(a,6))[0]<=0:raise ValueError("positive full metric")
        if self.mode.endswith('rank1')and np.linalg.norm(a)>2+1e-9:raise ValueError("bounded rank residual")
        a.flags.writeable=False;object.__setattr__(self,'coeff',a)

    @property
    def nbytes(self):return self.coeff.nbytes+8

    def distance(self,d):
        d=np.asarray(d,float)
        if d.ndim!=2 or d.shape[1]!=6 or not np.isfinite(d).all():raise ValueError("finite one-role displacement")
        if self.mode=='euclidean':v=np.sum(d*d,1)
        elif self.mode.endswith('rank1'):v=np.sum(d*d,1)+(d@self.coeff)**2
        elif self.mode in ('diagonal','raw_euclidean'):v=(d*d)@self.coeff
        else:v=np.einsum('ni,ij,nj->n',d,_smat(self.coeff,6),d)
        if np.any(v< -1e-9):raise ValueError("negative distance")
        return np.maximum(v,0)/self.norm


def fit_metric(mode,n,f,g,all_a,all_b,all_g,source_features,source_groups,scale,ridge,seed):
    w=group_weights(source_groups);x=source_features
    if mode=='euclidean':coeff=np.empty(0);st=dict(converged=True)
    elif mode=='raw_euclidean':coeff=scale**2;st=dict(converged=True)
    elif mode=='whitened':
        mu=w@x;d=x-mu;cov=(d*w[:,None]).T@d;z=.9*cov+.1*max(np.trace(cov)/6,1e-4)*np.eye(6)
        coeff=_svec(np.linalg.inv(z));st=dict(converged=True)
    elif mode=='pca_rank1':
        mu=w@x;d=x-mu;_,v=np.linalg.eigh((d*w[:,None]).T@d)
        coeff,st=fixed_rank1(n,f,g,ridge,v[:,-1])
    elif mode=='random_rank1':
        v=np.random.default_rng(seed).normal(size=6);coeff,st=fixed_rank1(n,f,g,ridge,v)
    elif mode=='learned_rank1':coeff,st=fit_rank1(n,f,g,ridge,seed)
    elif mode=='diagonal':coeff,st=fit_diagonal(n,f,g,ridge)
    elif mode=='full_psd':coeff,st=fit_psd(n,f,g,ridge)
    else:raise ValueError("source metric mode")
    raw=RoleMetric(mode,coeff,1.)
    norm=max(float(group_weights(all_g)@(.5*(raw.distance(all_a)+raw.distance(all_b)))),1e-10)
    return RoleMetric(mode,coeff,norm),st
