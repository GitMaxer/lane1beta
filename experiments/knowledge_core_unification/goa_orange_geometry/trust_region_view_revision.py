"""Detached source-view trust-region metric vs residual correction (observed task only)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .predictive_geometry_uncertainty import group_weights
D=12
BANDWIDTHS=(.5,1.,2.,4.,8.)
RIDGES=(.01,.1,1.,10.)
STEPS=(0.,.125,.25,.5,1.)
REG=.02
LIM=np.log(4.)

def scale(x,g):
    a=np.asarray(x,float);w=group_weights(g);m=w@a;s=np.sqrt(w@((a-m)**2));return m,np.maximum(s,.05)

def dist2(query,bank,theta):
    q=np.asarray(query,float);b=np.asarray(bank,float);t=np.asarray(theta,float)
    if q.ndim!=2 or b.ndim!=2 or q.shape[1]!=D or b.shape[1]!=D or t.shape not in ((D,),(len(q),D))or not np.isfinite(q).all()or not np.isfinite(b).all()or not np.isfinite(t).all():raise ValueError('explicit finite source geometry')
    d=(q[:,None]-b[None,:])**2
    w=np.exp(np.broadcast_to(t,(len(q),D)))
    return np.einsum('ijd,id->ij',d,w)

@dataclass(frozen=True)
class Backend:
    kind:str
    bank:np.ndarray
    values:np.ndarray
    prior:np.ndarray
    h:float
    def __post_init__(self):
        b=np.array(self.bank,float,copy=True);v=np.array(self.values,float,copy=True);p=np.array(self.prior,float,copy=True)
        if self.kind not in ('neighbor','krr')or b.ndim!=2 or b.shape[1]!=D or b.shape!=v.shape or p.shape!=(len(b),)or not len(b)or not np.isfinite(b).all()or not np.isfinite(v).all()or not np.isfinite(p).all()or(p<=0).any()or self.h not in BANDWIDTHS:raise ValueError('frozen source bank')
        for n,a in [('bank',b),('values',v),('prior',p)]:a.flags.writeable=False;object.__setattr__(self,n,a)
    @property
    def nbytes(self):return self.bank.nbytes+self.values.nbytes+self.prior.nbytes+8
    def predict(self,q,theta):
        d=dist2(q,self.bank,theta);s=-d/(2*self.h*self.h)
        if self.kind=='neighbor':
            s=s+np.log(self.prior)[None,:];p=np.exp(s-s.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        else:p=np.exp(s)
        return p@self.values

def fit_backend(X,Y,g,kind,h,lam=.1):
    w=group_weights(g)
    if kind=='neighbor':return Backend(kind,X,Y,w,h)
    if kind!='krr' or lam not in RIDGES:raise ValueError('known kernel bank')
    d=dist2(X,X,np.zeros(D));K=np.exp(-d/(2*h*h));alpha=np.linalg.solve(K+np.diag(lam/(w/w.mean())),Y)
    # prior not used by KRR, charge same explicit bank group array for comparison.
    return Backend(kind,X,alpha,w,h)

def loss_grad(theta,anchor,backend,dx2,y,w,reg=REG):
    v=np.exp(theta);d=np.einsum('ijd,d->ij',dx2,v);s=-d/(2*backend.h**2)
    if backend.kind=='neighbor':
        s+=np.log(backend.prior)[None,:];p=np.exp(s-s.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    else:p=np.exp(s)
    pred=p@backend.values;e=pred-y
    dot=e@backend.values.T
    if backend.kind=='neighbor':dot-=np.sum(e*pred,axis=1)[:,None]
    A=-(w[:,None]*p*dot)/(D*backend.h**2)
    f=float(w@np.mean(e*e,axis=1))+reg*float(np.mean((theta-anchor)**2))
    g=np.einsum('ij,ijd->d',A,dx2)*v+2*reg*(theta-anchor)/D
    return f,g

def fit_theta(backend,x,y,w,anchor):
    from scipy.optimize import minimize
    x=np.asarray(x,float);y=np.asarray(y,float);w=np.asarray(w,float);anchor=np.asarray(anchor,float)
    if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=D or w.shape!=(len(x),)or anchor.shape!=(D,)or not len(x)or not np.isfinite(w).all()or np.any(w<0)or not np.isclose(w.sum(),1):raise ValueError('explicit measured credit pairs')
    dx2=(x[:,None]-backend.bank[None,:])**2
    r=minimize(loss_grad,anchor.copy(),args=(anchor,backend,dx2,y,w),jac=True,method='L-BFGS-B',bounds=[(-LIM,LIM)]*D,
        options={'maxiter':160,'ftol':1e-10,'gtol':1e-7})
    return r.x.copy(),dict(converged=bool(r.success),iterations=int(r.nit),objective=float(r.fun),gradient_max=float(np.max(abs(r.jac))))

def residual_proposal(pred,y,w):
    return (np.asarray(w)@(np.asarray(y)-np.asarray(pred)))/(1+REG)

def source_gate(z,centroid,radius):
    q=np.asarray(z,float);c=np.asarray(centroid,float)
    if q.ndim!=2 or q.shape[1]!=D or c.shape!=(D,)or not np.isfinite(q).all()or not np.isfinite(c).all()or not np.isfinite(radius)or radius<0:raise ValueError('explicit source-only zone')
    return np.linalg.norm(q-c,axis=1)<=radius

def zone_fit(new_x,cal_x,cal_actor,revised):
    from .predictive_geometry_uncertainty import group_weights
    x=np.asarray(new_x,float);q=np.asarray(cal_x,float);g=np.asarray(cal_actor);a=np.asarray(revised,bool)
    if not len(x)or not a.any()or a.all():raise ValueError('independent source zone support')
    centroid=x.mean(0);mx=max(float(np.max(np.linalg.norm(x-centroid,axis=1))),1e-12)
    rows=[]
    for mult in (1.,1.25,1.5,2.,3.):
        radius=mx*mult;v=source_gate(q,centroid,radius)
        admit=float(group_weights(g[a])@v[a]);exclude=float(group_weights(g[~a])@(~v[~a]))
        rows.append(dict(radius=radius,revised_admission=admit,old_exclusion=exclude,balanced=.5*(admit+exclude)))
    r=max(rows,key=lambda a:(a['balanced'],-a['radius']))
    return centroid,r['radius'],rows

def apply_metric(backend,z,base_theta,proposal,gate,alpha):
    # One bank score per query. Outside gate the same numerical path exactly.
    t=np.asarray(base_theta)[None,:]+(np.asarray(gate,bool)[:,None]*alpha)*(np.asarray(proposal)-base_theta)[None,:]
    return backend.predict(z,t)

def apply_residual(base,proposal,gate,alpha):
    p=np.array(base,copy=True);g=np.asarray(gate,bool)
    p[g]+=alpha*np.asarray(proposal)[None,:]
    return p

def mse(pred,y,g,mask=None):
    if mask is not None:pred=pred[mask];y=y[mask];g=g[mask]
    return float(group_weights(g)@np.mean((pred-y)**2,axis=1))if len(g)else None

def trust_choice(predict,base,y,g,revised,gate):
    """Functional CAL region: revised improvement under fixed old-anchor guard."""
    old=~revised;baseline=mse(base,y,g,old);rows=[]
    for a in STEPS:
        p=predict(a);d=np.mean((p-base)**2,axis=1)
        drift=float(group_weights(g[old])@d[old]);mx=float(np.sqrt(np.max(d[old])))
        oldm=mse(p,y,g,old);newm=mse(p,y,g,revised)
        ok=drift<=.01+1e-12 and mx<=.25+1e-12 and oldm<=baseline*1.01+1e-12
        if len(np.unique(g[revised&gate]))<2 and a:ok=False
        rows.append(dict(alpha=a,revised_mse=newm,old_mse=oldm,old_drift_mse=drift,old_max_rms=mx,feasible=bool(ok)))
    best=min((r for r in rows if r['feasible']),key=lambda r:(r['revised_mse'],r['alpha']))
    return best,rows
