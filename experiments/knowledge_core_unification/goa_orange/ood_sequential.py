"""Source-only bounded support diagnostics for conditional chart acquisition."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from .sequential_chart import fit_linear,select_linear
from .benchmark_wisdm_interspace import weights,moments

METHODS=('gain_strict','nearest_gain','mahal_gain','shift_gain','shift_supported')

def _geometry(A,g):
    w=weights(g);mean,scale=moments(A,w);Z=(A-mean)/scale;C=Z.T@(w[:,None]*Z)+.1*np.eye(A.shape[1]);return mean,scale,Z,np.linalg.inv(C)

def _dist(A,mean,scale,Z,inv):
    X=(np.asarray(A,float)-mean)/scale
    # Block nearest distance avoids materializing query×inventory×width.
    q=np.sum(X*X,axis=1)[:,None]+np.sum(Z*Z,axis=1)[None,:]-2*X@Z.T
    nearest=np.sqrt(np.maximum(np.min(q,axis=1),0))
    maha=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',X,inv,X),0))
    return X,np.column_stack((nearest,maha))

@dataclass(frozen=True)
class SupportModel:
    mean:np.ndarray
    scale:np.ndarray
    fit_Z:np.ndarray
    inverse:np.ndarray
    thresholds:np.ndarray
    shift_gain:object
    fit_rows:int
    shift_rows:int
    execution_permitted:bool=field(default=False,init=False)
    @property
    def bytes(self):return sum(v.nbytes for v in (self.mean,self.scale,self.fit_Z,self.inverse,self.thresholds))+self.shift_gain.bytes
    @property
    def digest(self):
        h=sha256(repr((self.fit_rows,self.shift_rows)).encode())
        for v in (self.mean,self.scale,self.fit_Z,self.inverse,self.thresholds,self.shift_gain.W,self.shift_gain.b):h.update(v.tobytes())
        return h.hexdigest()
    def features(self,A):
        X,D=_dist(A,self.mean,self.scale,self.fit_Z,self.inverse);return X,D
    def method_bytes(self,method):
        common=self.mean.nbytes+self.scale.nbytes+8
        if method=='gain_strict':return 0
        if method=='nearest_gain':return common+self.fit_Z.nbytes
        if method=='mahal_gain':return common+self.inverse.nbytes
        return self.bytes
    def evaluate(self,base,A,method):
        if method=='gain_strict':return base.score(A,'gain'),np.ones(len(A),bool)
        if method=='nearest_gain':
            X=(np.asarray(A,float)-self.mean)/self.scale;Z=self.fit_Z;q=np.sum(X*X,axis=1)[:,None]+np.sum(Z*Z,axis=1)[None,:]-2*X@Z.T;d=np.sqrt(np.maximum(np.min(q,axis=1),0))
            return base.score(A,'gain'),d<=self.thresholds[0]
        if method=='mahal_gain':
            X=(np.asarray(A,float)-self.mean)/self.scale;d=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',X,self.inverse,X),0))
            return base.score(A,'gain'),d<=self.thresholds[1]
        X,D=self.features(A)
        if method in ('shift_gain','shift_supported'):
            score=self.shift_gain.predict(np.column_stack((X,D/self.thresholds))).reshape(-1);ok=score>0
            if method=='shift_supported':ok=ok&(D[:,0]<=self.thresholds[0])&(D[:,1]<=self.thresholds[1])
            return score,ok
        raise ValueError('explicit source support method')

def _quantile(v,g,f=.9):
    w=weights(g);order=np.argsort(v,kind='stable');return float(v[order[min(np.searchsorted(np.cumsum(w[order]),f),len(order)-1)]])

def fit_support(A,B,Y,g,region):
    A,B,Y,g,region=map(np.asarray,(A,B,Y,g,region))
    if A.ndim!=2 or B.shape!=A.shape or Y.shape!=A.shape or g.shape!=(len(A),)or region.shape!=(len(A),)or len(set(g))<4 or len(set(region))<2 or not all(np.isfinite(v).all()for v in(A,B,Y)):raise ValueError('explicit FIT source regions and independent actors')
    mean,scale,Z,inv=_geometry(A,g);seen=np.zeros(len(A),int);ordinary=np.empty((len(A),2));cross_d=np.empty((len(A),2));gain=np.empty(len(A));cross_x=np.empty_like(A)
    for u in sorted(set(g)):
        train=g!=u;te=~train;mu,sc,z,iv=_geometry(A[train],g[train]);_,ordinary[te]=_dist(A[te],mu,sc,z,iv)
        for v in sorted(set(region[te])):
            tr=train&(region!=v);test=te&(region==v)
            if len(set(g[tr]))<3 or len(tr.nonzero()[0])<A.shape[1]+1:raise ValueError('insufficient simulated shifted support')
            mu,sc,z,iv=_geometry(A[tr],g[tr]);cross_x[test],cross_d[test]=_dist(A[test],mu,sc,z,iv)
            f,_=select_linear(A[tr],Y[tr],g[tr]);j,_=select_linear(np.column_stack((A[tr],B[tr])),Y[tr],g[tr]);sy=moments(Y[tr],weights(g[tr]))[1]
            a=np.mean(((f.predict(A[test])-Y[test])/sy)**2,axis=1);b=np.mean(((j.predict(np.column_stack((A[test],B[test])))-Y[test])/sy)**2,axis=1);gain[test]=a-b;seen[test]+=1
    if not np.all(seen==1):raise ValueError('exact shifted FIT cross-validation coverage')
    threshold=np.maximum([_quantile(ordinary[:,i],g)for i in range(2)],1e-8)
    # Training uses fold-local standardized source coordinates and distances;
    # inference uses full FIT geometry, no target/region label at serve.
    gm=fit_linear(np.column_stack((cross_x,cross_d/threshold)),gain[:,None],g,.1)
    return SupportModel(mean,scale,Z,inv,threshold,gm,len(A),int(seen.sum()))

@dataclass(frozen=True)
class OODGate:
    method:str
    threshold:float
    cal_gain:float
    cal_random_gain:float
    cal_fraction:float
    cal_rejected_fraction:float
    cal_groups:int
    active:bool
    execution_permitted:bool=field(default=False,init=False)

def _choose(score,ok,ids,cap):
    if type(cap)is not int or cap<0 or len(set(ids))!=len(ids)or len(ids)!=len(score):raise ValueError('exact source-only budget')
    k=sorted(np.flatnonzero(ok),key=lambda i:(-float(score[i]),str(ids[i])))[:cap];out=np.zeros(len(score),bool);out[k]=True
    return out

def matched_random(k,g,ids,seed=0):
    out=np.zeros(len(k),bool)
    for u in sorted(set(g)):
        pool=np.flatnonzero(g==u);v=sorted(pool,key=lambda i:sha256(f'{seed}:{ids[i]}'.encode()).digest());out[v[:int(k[pool].sum())]]=True
    return out

def calibrate_support(base,support,A,B,Y,g,ids,method):
    A,B,Y,g=map(np.asarray,(A,B,Y,g))
    if len(set(g))<2:raise ValueError('independent CAL groups')
    score,ok=support.evaluate(base,A,method);w=weights(g)
    threshold=_quantile(score,g,.5);eligible=ok&(score>=threshold);chosen=_choose(score,eligible,ids,len(ids)//2)
    a=np.mean(((base.first.predict(A)-Y)/base.target_scale)**2,axis=1);b=np.mean(((base.both(A,B)-Y)/base.target_scale)**2,axis=1);base_loss=float(w@a);delta=a-b
    gain=float(w@(delta*chosen))/max(base_loss,1e-12)
    # Strong matched random: best of 3 predeclared deterministic draws,
    # same CAL actor-wise read counts; no HELD labels or target in selection.
    rand=max(float(w@(delta*matched_random(chosen,g,ids,s)))/max(base_loss,1e-12)for s in(11,23,37))
    ng=len(set(g[chosen]));active=bool(chosen.any()and gain>=.05 and gain>=rand and ng==len(set(g)))
    return OODGate(method,threshold,gain,rand,float(w@chosen),float(w@(~ok)),ng,active)

def choose_support(base,support,gate,A,ids,cap):
    score,ok=support.evaluate(base,A,gate.method);eligible=ok&(score>=gate.threshold)&gate.active
    return _choose(score,eligible,ids,cap),ok,score
