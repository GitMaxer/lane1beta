"""Experimental directed relation orientation between explicit same-actor endpoints.
Predictive candidate only; no graph traversal, observed causal transition or
source/target identity authority.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from .benchmark_wisdm_interspace import weights,moments,fit_ridge

K=4
def _frozen(x):
    a=np.asarray(x,float);return np.frombuffer(a.tobytes(),dtype=np.float64).reshape(a.shape)

@dataclass(frozen=True)
class Endpoint:
    actor:int
    context:str
    view:str
    source_sha:str
    coordinate:tuple
    def __post_init__(self):
        if type(self.actor)is not int or type(self.context)is not str or not self.context or type(self.view)is not str or not self.view or type(self.source_sha)is not str or len(self.source_sha)!=64 or any(c not in '0123456789abcdef'for c in self.source_sha)or type(self.coordinate)is not tuple or not self.coordinate or not np.isfinite(self.coordinate).all():raise ValueError('explicit observed endpoint')
@dataclass(frozen=True)
class DirectedRelation:
    first:Endpoint
    second:Endpoint
    def __post_init__(self):
        if type(self.first)is not Endpoint or type(self.second)is not Endpoint or self.first.actor!=self.second.actor or self.first.view!=self.second.view or self.first.source_sha==self.second.source_sha or self.first.context==self.second.context or len(self.first.coordinate)!=len(self.second.coordinate):raise ValueError('explicit same-actor view, distinct endpoints')
    def reversed(self):return DirectedRelation(self.second,self.first)

def fit_origin_ridge(X,Y,g,fraction):
    X=np.asarray(X,float);Y=np.asarray(Y,float);w=weights(g);G=X.T@(w[:,None]*X);C=X.T@(w[:,None]*Y);scale=float(np.trace(G)/X.shape[1])
    return np.linalg.solve(G+(fraction*max(scale,1e-12)+1e-10)*np.eye(len(G)),C)

def gate_centers(M,g,K=K,random=False,seed=1):
    w=weights(g);mu=w@M
    if random:
        rng=np.random.default_rng(seed);groups=rng.permutation(sorted(set(g)))[:K];ids=[int(rng.choice(np.flatnonzero(g==a)))for a in groups];rest=np.asarray([i for i in range(len(M))if i not in ids]);ids.extend(map(int,rng.choice(rest,K-len(ids),replace=False)))if len(ids)<K else None;C=M[ids].copy()
    else:
        ids=[int(np.argmax(np.sum((M-mu)**2,axis=1)))]
        for _ in range(K-1):
            C=M[ids];d=np.min(np.sum((M[:,None]-C[None])**2,axis=2),axis=1);ids.append(int(np.argmax(d)))
        C=M[ids].copy()
        for _ in range(12):
            idx=np.argmin(np.sum((M[:,None]-C[None])**2,axis=2),axis=1);new=C.copy()
            for k in range(K):
                m=idx==k
                if m.any():new[k]=w[m]@M[m]/w[m].sum()
            if np.linalg.norm(new-C)<1e-10:break
            C=new
    dist=np.sum((M[:,None]-C[None])**2,axis=2);temperature=max(float(np.median(np.min(dist,axis=1))),.1)
    return C,temperature

def gates(M,C,T):
    dist=np.sum((M[:,None]-C[None])**2,axis=2);z=-dist/T;z-=z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
    return p,np.min(dist,axis=1),-np.sum(p*np.log(np.maximum(p,1e-30)),axis=1)

@dataclass(frozen=True,eq=False)
class RelationModel:
    kind:str
    matrix:np.ndarray
    centers:np.ndarray|None=None
    temperature:float|None=None
    mean:np.ndarray|None=None
    basis:np.ndarray|None=None
    scale:np.ndarray|None=None
    pair_origins:tuple=()
    fraction:float=0.
    fallback_matrix:np.ndarray|None=None
    execution_permitted:bool=field(default=False,init=False)
    @property
    def model_bytes(self):
        return sum(a.nbytes for a in (self.matrix,self.centers,self.mean,self.basis,self.scale,self.fallback_matrix)if a is not None)+(8 if self.temperature is not None else 0)+sum(len(a.encode())+len(b.encode())+x.nbytes+y.nbytes+4 for a,b,x,y in self.pair_origins)
    def predict(self,x1,x2,contexts=None):
        x1=np.asarray(x1,float);x2=np.asarray(x2,float)
        if x1.ndim!=2 or x1.shape!=x2.shape or x1.shape[1]!=self.matrix.shape[1]or not np.isfinite(x1).all()or not np.isfinite(x2).all():raise ValueError('explicit observed source endpoints')
        D=x2-x1;M=(x1+x2)*.5
        if self.kind in ('gated','random_gate'):
            p,_,_=gates(M,self.centers,self.temperature);return (p[:,:,None]*D[:,None,:]).reshape(len(D),-1)@self.matrix
        if self.kind=='linear_context':
            z=(M-self.mean)@self.basis/self.scale;return (np.column_stack((np.ones(len(D)),z))[:,:,None]*D[:,None,:]).reshape(len(D),-1)@self.matrix
        if self.kind in ('pair_mean','pair_residual','budget_pair'):
            if contexts is None or len(contexts)!=len(D):raise ValueError('explicit observed endpoint contexts')
            by={(a,b):(x,y)for a,b,x,y in self.pair_origins};out=D@(self.matrix if self.fallback_matrix is None else self.fallback_matrix)
            for i,(a,b)in enumerate(contexts):
                rev=a>b;k=(b,a)if rev else(a,b);z=by.get(k)
                if z is None:continue
                dx,dy=z;sign=-1 if rev else 1
                out[i]=sign*dy if self.kind in ('pair_mean','budget_pair')else (D[i]-sign*dx)@self.matrix+sign*dy
            return out
        return D@self.matrix

def fit_relation(kind,x1,x2,y1,y2,g,contexts,fraction,seed=1):
    D=x2-x1;T=y2-y1;M=(x1+x2)*.5;d=D.shape[1]
    if kind=='zero':return RelationModel(kind,_frozen(np.zeros((d,d))))
    if kind=='identity':return RelationModel(kind,_frozen(np.eye(d)))
    if kind=='endpoint':
        A,_=fit_ridge(np.concatenate((x1,x2)),np.concatenate((y1,y2)),np.concatenate((g,g)),fraction);return RelationModel(kind,_frozen(A),fraction=fraction)
    if kind=='global':return RelationModel(kind,_frozen(fit_origin_ridge(D,T,g,fraction)),fraction=fraction)
    if kind in ('gated','random_gate'):
        C,temp=gate_centers(M,g,random=kind=='random_gate',seed=seed);p,_,_=gates(M,C,temp);Z=(p[:,:,None]*D[:,None,:]).reshape(len(D),-1);A=fit_origin_ridge(Z,T,g,fraction)
        return RelationModel(kind,_frozen(A),_frozen(C),temp,fraction=fraction)
    if kind=='linear_context':
        w=weights(g);mu=w@M;z=M-mu;_,_,vh=np.linalg.svd(z*np.sqrt(w)[:,None],full_matrices=False);B=vh[:K-1].T;Z=z@B;scale=np.maximum(np.sqrt(w@(Z**2)),.01);Z=Z/scale
        F=(np.column_stack((np.ones(len(D)),Z))[:,:,None]*D[:,None,:]).reshape(len(D),-1);A=fit_origin_ridge(F,T,g,fraction)
        return RelationModel(kind,_frozen(A),mean=_frozen(mu),basis=_frozen(B),scale=_frozen(scale),fraction=fraction)
    if kind in ('pair_mean','pair_residual'):
        pairs=sorted(set(contexts));orig=[];R=D.copy();S=T.copy()
        for a,b in pairs:
            if a>=b:raise ValueError('canonical FIT relation order')
            m=np.asarray([v==(a,b)for v in contexts]);w=weights(g[m]);dx=w@D[m];dy=w@T[m];orig.append((a,b,_frozen(dx),_frozen(dy)));R[m]-=dx;S[m]-=dy
        A=fit_origin_ridge(D,T,g,fraction)if kind=='pair_mean' else fit_origin_ridge(R,S,g,fraction)
        return RelationModel(kind,_frozen(A),pair_origins=tuple(orig),fraction=fraction,fallback_matrix=_frozen(fit_origin_ridge(D,T,g,fraction))if kind=='pair_residual'else None)
    raise ValueError('known relation model')

def direction_cosine(a,b,epsilon=.05):
    a,b=np.asarray(a,float),np.asarray(b,float);na=np.linalg.norm(a,axis=1);nb=np.linalg.norm(b,axis=1)
    valid=(na>epsilon)&(nb>epsilon);cos=np.full(len(a),-1.);cos[valid]=np.clip(np.sum(a[valid]*b[valid],axis=1)/(na[valid]*nb[valid]),-1.,1.)
    return cos,valid

def diagnostic_scores(local,global_pred,model,x1,x2):
    midpoint=(x1+x2)*.5;_,dist,entropy=gates(midpoint,model.centers,model.temperature);agree,_=direction_cosine(local,global_pred)
    return dict(agreement=agree,context_support=-dist,gate_certainty=-entropy,predicted_norm=np.linalg.norm(local,axis=1),source_displacement=np.linalg.norm(x2-x1,axis=1))

def qualify(scores,correct,g,*,accuracy=.8,min_groups=8):
    scores=np.asarray(scores,float);correct=np.asarray(correct,bool);g=np.asarray(g);w=weights(g);order=np.argsort(-scores,kind='stable');best=None;mass=good=0.;seen=set()
    # Thresholds include every equal-score tie, no partial-tie held selection.
    for i,k in enumerate(order):
        mass+=w[k];good+=w[k]*correct[k];seen.add(g[k])
        if i+1<len(order)and scores[order[i+1]]==scores[k]:continue
        if len(seen)>=min_groups and good/max(mass,1e-12)>=accuracy:best=float(scores[k])
    return best

def qualify_context_pairs(contexts,correct,g,*,accuracy=.8,min_groups=8):
    """Independent CAL only, exact explicit context pair inventory.
    An unobserved/unqualified pair has no delegated context permission.
    """
    g=np.asarray(g);correct=np.asarray(correct,bool)
    if len(contexts)!=len(g)or correct.shape!=g.shape:raise ValueError('explicit CAL relation groups')
    keys=tuple(tuple(sorted(v))for v in contexts);out={}
    for key in sorted(set(keys)):
        mask=np.asarray([v==key for v in keys]);n=len(set(g[mask]));w=weights(g[mask]);score=float(w@correct[mask])
        if n>=min_groups and score>=accuracy:out[key]=(score,n)
    return out

def fit_budget_pair(x1,x2,y1,y2,g,contexts,global_model,gains,*,budget,min_groups=8):
    """FIT-only explicit pair mean selected by actor-held CV utility.
    Exactly the selected global relation fallback; no target guessing for
    unmeasured pair origins. Store only target displacement, not source origin.
    """
    if type(global_model)is not RelationModel or global_model.kind!='global' or type(budget)is not int or budget<global_model.model_bytes:raise ValueError('explicit global fallback and budget')
    T=y2-y1;entries=[];cost=global_model.model_bytes
    for key in sorted(gains,key=lambda k:(-gains[k],k)):
        if gains[key]<=0:continue
        a,b=key;m=np.asarray([v==key for v in contexts])
        if len(set(g[m]))<min_groups:continue
        dy=weights(g[m])@T[m];extra=len(a.encode())+len(b.encode())+dy.nbytes+4
        if cost+extra>budget:continue
        entries.append((a,b,_frozen(np.empty(0)),_frozen(dy)));cost+=extra
    model=RelationModel('budget_pair',global_model.matrix,pair_origins=tuple(entries),fraction=global_model.fraction)
    if model.model_bytes!=cost or cost>budget:raise ArithmeticError('pair model allocation')
    return model
