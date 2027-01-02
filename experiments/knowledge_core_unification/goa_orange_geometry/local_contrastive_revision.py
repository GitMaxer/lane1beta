"""Detached directed retrieval residuals for explicit observed actor candidate sets."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from .predictive_geometry_uncertainty import group_weights
D=12
MODES=('rank1','diag','bias','bias_linear','matched_simple')
REGS=(.01,.1,1.)
STEPS=(0.,.125,.25,.5,1.)

@dataclass(frozen=True)
class Inventory:
    x:np.ndarray
    y:np.ndarray
    mask:np.ndarray
    t:np.ndarray
    actor:np.ndarray
    act:np.ndarray
    ids:np.ndarray
    candidate_ids:np.ndarray
    def __post_init__(self):
        n=len(self.x);k=self.y.shape[1]
        if self.x.shape!=(n,D)or self.y.shape!=(n,k,D)or self.mask.shape!=(n,k)or self.t.shape!=(n,)or self.actor.shape!=(n,)or self.act.shape!=(n,)or self.ids.shape!=(n,)or self.candidate_ids.shape!=(n,k)or not n or not np.isfinite(self.x).all()or not np.isfinite(self.y).all()or not self.mask[np.arange(n),self.t].all():raise ValueError('explicit paired candidate inventory')
        for name in ('x','y','mask','t','actor','act','ids','candidate_ids'):
            v=np.array(getattr(self,name),copy=True);v.flags.writeable=False;object.__setattr__(self,name,v)
    @property
    def digest(self):
        h=hashlib.sha256(b'GEO38:explicit-view-inventory:v1\0')
        for name in ('x','y','mask','t','actor','act','ids','candidate_ids'):
            a=np.ascontiguousarray(getattr(self,name));h.update(str(a.shape).encode()+b'\0');h.update(a.tobytes())
        return h.hexdigest()
    @property
    def comparisons(self):return int(self.mask.sum())
    def relabel(self,t):return Inventory(self.x,self.y,self.mask,np.asarray(t),self.actor,self.act,self.ids,self.candidate_ids)

def make_inventory(X,Y,actor,act,qids,poolmask,seed):
    q=np.asarray(qids,int);a=np.asarray(actor);p=np.asarray(poolmask,bool)
    pools={}
    for g in np.unique(a[q]):
        ids=np.flatnonzero((a==g)&p)
        pools[g]=np.random.default_rng(seed+int(g)*1009).permutation(ids)
    K=max(map(len,pools.values()));n=len(q);yy=np.zeros((n,K,D));mask=np.zeros((n,K),bool);t=np.empty(n,int);cc=np.full((n,K),-1,int)
    for i,j in enumerate(q):
        ids=pools[a[j]];loc=np.flatnonzero(ids==j)
        if len(loc)!=1:raise ValueError('actual paired view missing from candidate pool')
        k=len(ids);yy[i,:k]=Y[ids];mask[i,:k]=True;t[i]=loc[0];cc[i,:k]=ids
    return Inventory(X[q],yy,mask,t,a[q],act[q],q,cc)

def merge(inv,weights=None):
    k=max(v.y.shape[1]for v in inv);ys=[];ms=[];cs=[]
    for v in inv:
        p=k-v.y.shape[1];ys.append(np.pad(v.y,((0,0),(0,p),(0,0))));ms.append(np.pad(v.mask,((0,0),(0,p))));cs.append(np.pad(v.candidate_ids,((0,0),(0,p)),constant_values=-1))
    out=Inventory(np.concatenate([v.x for v in inv]),np.concatenate(ys),np.concatenate(ms),np.concatenate([v.t for v in inv]),np.concatenate([v.actor for v in inv]),
        np.concatenate([v.act for v in inv]),np.concatenate([v.ids for v in inv]),np.concatenate(cs))
    w=group_weights(out.actor)if weights is None else np.concatenate([group_weights(v.actor)*a for v,a in zip(inv,weights)])
    return out,w

def shuffle_positive(inv):
    t=np.array(inv.t,copy=True);changed=0
    for g in np.unique(inv.actor):
        ii=np.flatnonzero(inv.actor==g)
        if len(ii)>1:
            # Candidate permutation is shared among same-actor queries.
            for j in ii[1:]:
                if not np.array_equal(inv.candidate_ids[j],inv.candidate_ids[ii[0]]):raise AssertionError('candidate pool mismatch')
            t[ii]=inv.t[np.roll(ii,1)]
        else:
            j=ii[0];k=int(inv.mask[j].sum());t[j]=(int(t[j])+1)%k
        changed+=int(np.sum(t[ii]!=inv.t[ii]))
    if changed!=len(t):raise AssertionError('sham did not mismatch all observed pairs')
    return inv.relabel(t),changed

def global_features(inv,mode):
    x=inv.x;y=inv.y
    if mode=='cross_full':f=(-2*x[:,None,:,None]*y[:,:,None,:]).reshape(len(x),y.shape[1],D*D)
    elif mode=='cross_diagonal':f=-2*x[:,None,:]*y
    else:raise ValueError('known root directed score')
    return np.concatenate((f,y*y),axis=2)/D

def global_score(inv,theta,mode='cross_full'):
    return global_features(inv,mode)@np.asarray(theta,float)

def local_features(inv,mode):
    y=inv.y;x=inv.x
    if mode=='diag':return np.concatenate((-2*x[:,None,:]*y,y*y),axis=2)/D
    if mode=='bias':return np.concatenate((-2*y,y*y),axis=2)/D
    if mode in ('bias_linear','matched_simple'):return -2*y/D
    raise ValueError('linear local correction')

def local_score(inv,theta,mode):
    t=np.asarray(theta,float)
    if mode=='rank1':return -2*(inv.x@t[:D])[:,None]*(inv.y@t[D:])/D
    return local_features(inv,mode)@t

def probabilities(s,mask):
    z=np.where(mask,-s,-np.inf);l=logsumexp(z,axis=1);return np.exp(z-l[:,None]),l

def linear_objective(theta,F,base,mask,t,w,center,reg):
    s=base+F@theta;p,l=probabilities(s,mask);delta=theta-center
    f=float(w@(s[np.arange(len(t)),t]+l))+reg*np.mean(delta**2)
    g=w@(F[np.arange(len(t)),t]-np.einsum('nk,nkd->nd',p,F))+2*reg*delta/len(theta)
    return f,g

def squash(a):
    s=np.sqrt(1+np.dot(a,a));return 2*a/s
def backward(a,g):
    s=np.sqrt(1+np.dot(a,a));return 2*g/s-2*a*np.dot(a,g)/(s**3)

def rank_objective(raw,inv,base,w,reg):
    a=raw[:D];b=raw[D:];u=squash(a);v=squash(b)
    l=inv.x@u;r=inv.y@v;s=base-2*l[:,None]*r/D;p,logz=probabilities(s,inv.mask)
    e=-p;e[np.arange(len(inv.t)),inv.t]+=1;e*=w[:,None]
    gu=(-2/D)*inv.x.T@np.sum(e*r,axis=1);gv=(-2/D)*np.einsum('nk,n,nkd->d',e,l,inv.y)
    f=float(w@(s[np.arange(len(inv.t)),inv.t]+logz))+reg*float(np.mean(np.r_[u,v]**2))
    gu+=reg*u/D;gv+=reg*v/D
    return f,np.r_[backward(a,gu),backward(b,gv)]

def fit_local(inv,basecoef,w,mode,reg,seed):
    if mode not in MODES or reg not in REGS:raise ValueError('bounded local proposal')
    base=global_score(inv,basecoef);p0=np.asarray(basecoef)[-D:]
    if mode=='matched_simple':
        p,_=probabilities(base,inv.mask);b=w@(inv.y[np.arange(len(inv.t)),inv.t]-np.einsum('nk,nkd->nd',p,inv.y))
        t=np.clip(b,-2.,2.);return t,dict(converged=True,iterations=0,objective=None)
    if mode=='rank1':
        p,_=probabilities(base,inv.mask);e=-p;e[np.arange(len(inv.t)),inv.t]+=1;e*=w[:,None]
        G=(-2/D)*np.einsum('nk,nd,nkf->df',e,inv.x,inv.y)
        U,s,V=np.linalg.svd(G,full_matrices=False)
        rng=np.random.default_rng(seed);a=rng.normal(size=2*D);a=.1*a/max(np.linalg.norm(a),1e-12)
        starts=[np.r_[.1*U[:,0],-.1*V[0]],a]
        rs=[minimize(rank_objective,z,args=(inv,base,w,reg),jac=True,method='L-BFGS-B',bounds=[(-3.,3.)]*(2*D),options={'maxiter':160,'ftol':1e-10,'gtol':1e-7})for z in starts]
        r=min(rs,key=lambda q:q.fun);t=np.r_[squash(r.x[:D]),squash(r.x[D:])]
        return t,dict(converged=bool(r.success),iterations=int(r.nit),objective=float(r.fun),starts=[dict(converged=bool(z.success),iterations=int(z.nit),objective=float(z.fun))for z in rs])
    F=local_features(inv,mode);n=F.shape[-1];center=np.zeros(n)
    bounds=[(-2.,2.)]*D
    if n==2*D:bounds+= [(max(-2.,-float(p)),2.)for p in p0]
    r=minimize(linear_objective,center,args=(F,base,inv.mask,inv.t,w,center,reg),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':160,'ftol':1e-10,'gtol':1e-7})
    return r.x.copy(),dict(converged=bool(r.success),iterations=int(r.nit),objective=float(r.fun))

def global_refit(inv,initial,w,reg):
    F=global_features(inv,'cross_full');center=np.r_[np.eye(D).ravel(),np.ones(D)]
    r=minimize(linear_objective,np.asarray(initial,float),args=(F,np.zeros(inv.mask.shape),inv.mask,inv.t,w,center,reg),jac=True,method='L-BFGS-B',
      bounds=[(-8.,8.)]*(D*D)+[(0.,8.)]*D,options={'maxiter':256,'ftol':1e-10,'gtol':1e-7})
    return r.x.copy(),dict(converged=bool(r.success),iterations=int(r.nit),objective=float(r.fun))

def apply_local(base,delta,gate,alpha):
    p=np.array(base,copy=True);g=np.asarray(gate,bool);p[g]+=alpha*np.asarray(delta)[g];return p

def ranks(inv,s):
    return np.sum(inv.mask&(s<=s[np.arange(len(inv.t)),inv.t][:,None]),axis=1)

def winners(inv,s):return np.argmin(np.where(inv.mask,s,np.inf),axis=1)

def mrr(inv,s,m):
    r=ranks(inv,s)[m];g=inv.actor[m]
    return float(group_weights(g)@(1/r))if len(r)else None

def trust_choice(predict,base,inv,revised,gate):
    old=~revised;bm=mrr(inv,base,old);bw=winners(inv,base);w=group_weights(inv.actor[old]);out=[]
    for a in STEPS:
        p=predict(a);om=mrr(inv,p,old);nm=mrr(inv,p,revised)
        change=float(w@(winners(inv,p)[old]!=bw[old]))
        ok=om>=bm-.01-1e-12 and change<=.05+1e-12
        if a and len(np.unique(inv.actor[revised&gate]))<2:ok=False
        out.append(dict(alpha=a,revised_mrr=nm,old_mrr=om,old_winner_change=change,feasible=bool(ok)))
    best=max((r for r in out if r['feasible']),key=lambda r:(r['revised_mrr'],-r['alpha']))
    return best,out
