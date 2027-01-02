"""Source-only conditional second chart acquisition (forecast, not source truth)."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from .benchmark_wisdm_interspace import weights,moments

@dataclass(frozen=True)
class Linear:
    W:np.ndarray
    b:np.ndarray
    def predict(self,x): return np.asarray(x,float)@self.W+self.b
    @property
    def bytes(self):return self.W.nbytes+self.b.nbytes

def fit_linear(x,y,g,alpha):
    w=weights(g);mx,sx=moments(x,w);my,sy=moments(y,w);X=(x-mx)/sx;Y=(y-my)/sy
    W=np.linalg.solve(X.T@(w[:,None]*X)+alpha*np.eye(X.shape[1]),X.T@(w[:,None]*Y))/sx[:,None]*sy[None,:]
    return Linear(W,my-mx@W)

def select_linear(x,y,g):
    scores=[]
    for a in (.001,.01,.1,1.):
        loss=[]
        for u in sorted(set(g)):
            m=g!=u;f=fit_linear(x[m],y[m],g[m],a);_,s=moments(y[m],weights(g[m]));loss.append(float(np.mean(((f.predict(x[~m])-y[~m])/s)**2)))
        scores.append((float(np.mean(loss)),a))
    return fit_linear(x,y,g,min(scores)[1]),min(scores)[1]

@dataclass(frozen=True)
class SequentialModel:
    first:Linear
    second:Linear
    joint:Linear
    score_model:Linear
    source_mean:np.ndarray
    source_scale:np.ndarray
    target_scale:np.ndarray
    fusion_weight:float
    execution_permitted:bool=field(default=False,init=False)
    @property
    def bytes(self):return sum(m.bytes for m in (self.first,self.second,self.joint,self.score_model))+self.source_mean.nbytes+self.source_scale.nbytes+self.target_scale.nbytes+8
    @property
    def digest(self):
        h=sha256()
        for m in (self.first,self.second,self.joint,self.score_model):h.update(m.W.tobytes());h.update(m.b.tobytes())
        for a in (self.source_mean,self.source_scale,self.target_scale):h.update(a.tobytes())
        h.update(np.asarray(self.fusion_weight,dtype='<f8').tobytes());return h.hexdigest()
    def score(self,A,method):
        A=np.asarray(A,float);x=(A-self.source_mean)/self.source_scale
        if method=='gain':return self.score_model.predict(x).reshape(-1)
        if method=='norm':return np.mean(x*x,axis=-1).reshape(-1)
        raise ValueError('source-only score')
    def both(self,A,B,kind='joint'):
        if kind=='joint':return self.joint.predict(np.concatenate((A,B),axis=-1))
        if kind=='fusion':return self.fusion_weight*self.first.predict(A)+(1-self.fusion_weight)*self.second.predict(B)
        raise ValueError('explicit paired operator')

def fit_sequential(A,B,Y,g):
    A,B,Y,g=map(np.asarray,(A,B,Y,g))
    if A.ndim!=2 or B.shape!=A.shape or Y.shape!=A.shape or g.shape!=(len(A),)or len(set(g))<4 or not all(np.isfinite(v).all()for v in(A,B,Y)):raise ValueError('independent exact paired FIT inventory')
    X=np.column_stack((A,B));f,af=select_linear(A,Y,g);s,as_=select_linear(B,Y,g);j,aj=select_linear(X,Y,g)
    gain=np.empty(len(A));loss=np.empty((len(A),5));target_scale=moments(Y,weights(g))[1]
    # Nested fold-only ridge selection for honest OOF gain targets.
    for u in sorted(set(g)):
        m=g!=u
        fa,_=select_linear(A[m],Y[m],g[m]);fb,_=select_linear(B[m],Y[m],g[m]);fj,_=select_linear(X[m],Y[m],g[m]);pa,pb,pj=fa.predict(A[~m]),fb.predict(B[~m]),fj.predict(X[~m]);scale=moments(Y[m],weights(g[m]))[1]
        e=lambda p:np.mean(((p-Y[~m])/scale)**2,axis=1)
        gain[~m]=e(pa)-e(pj)
        for k,t in enumerate((0.,.25,.5,.75,1.)):loss[~m,k]=e(t*pa+(1-t)*pb)
    alpha=(0.,.25,.5,.75,1.)[int(np.argmin(weights(g)@loss))]
    mean,scale=moments(A,weights(g));Z=(A-mean)/scale;gm=fit_linear(Z,gain[:,None],g,.1)
    return SequentialModel(f,s,j,gm,mean,scale,target_scale,float(alpha))

@dataclass(frozen=True)
class SequentialGate:
    method:str
    threshold:float
    cal_fraction:float
    cal_gain:float
    cal_groups:int
    active:bool
    execution_permitted:bool=field(default=False,init=False)
    def select(self,m,A):return (m.score(A,self.method)>=self.threshold)&self.active

def calibrate_sequential(model,A,B,Y,g,method='gain',fraction=.5):
    A,B,Y,g=map(np.asarray,(A,B,Y,g))
    if len(set(g))<2 or not 0<fraction<1:raise ValueError('independent CAL groups')
    score=model.score(A,method);w=weights(g);order=np.argsort(-score,kind='stable');i=min(int(np.searchsorted(np.cumsum(w[order]),fraction)),len(order)-1);threshold=float(score[order[i]]);k=score>=threshold
    if not np.any(k):raise ValueError('no CAL chart requests')
    p=model.first.predict(A);q=p.copy();q[k]=model.both(A[k],B[k]);a=np.mean(((p-Y)/model.target_scale)**2,axis=1);b=np.mean(((q-Y)/model.target_scale)**2,axis=1)
    gain=1-float(w@b)/max(float(w@a),1e-12);cg=len(set(g[k]))
    return SequentialGate(method,threshold,float(w@k),gain,cg,bool(gain>=.05 and cg==len(set(g))))


def cap_source_requests(model,gate,A,identities,cap):
    """Strict integer read budget, no target or second chart inspected."""
    A=np.asarray(A,float)
    if type(cap)is not int or cap<0 or len(identities)!=len(A)or len(set(identities))!=len(A):raise ValueError('explicit unique source inventory and hard cap')
    score=model.score(A,gate.method);eligible=np.flatnonzero(gate.select(model,A));chosen=sorted(eligible,key=lambda i:(-float(score[i]),str(identities[i])))[:cap]
    out=np.zeros(len(A),bool);out[chosen]=True
    return out
