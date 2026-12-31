"""M402: low-parameter composition, independently checked channel residuals.
The inferred graph supplies a two-query plan; it does not prove additive
sensor consequences. Per-channel FIT ridge/identity candidates estimate
predictive variance with leave-one-FIT-group-out residuals. CAL-A chooses
one candidate per channel; disjoint CAL-B validates paired gain vs prior.
Engineering guard (>=3/4 wins, mean NLL gain >=.005), NOT a population
risk guarantee. No query if all channels decline. Graph revocation blocks
all derived receipts.
"""
from dataclasses import dataclass
from threading import RLock
import numpy as np
from scipy.special import ndtr
from .active_observer_context import ACTIONS,_pin
from .conditional_observer_geometry import MeasuredDelta
from .ranked_transition_discovery import RankedTransitionDiscovery,RankedGraphHypothesis
from .anonymous_transition_discovery import profiles
from .compositional_graph_forecast import compose_plan
from .knowledge_numeric_primitives import frozen,digest_array

MODES=('prior','ridge10','ridge1','ridge.1','sum')
def _coef(X,Y,mode):
    mx=X.mean(0);my=Y.mean(0);x=X-mx;y=Y-my;beta=np.empty((6,2))
    for c in range(6):
        z=x[:,:,c];K=z.T@z/len(X)
        if mode=='prior':b=np.zeros(2)
        elif mode=='sum':b=np.ones(2)
        else:
            reg=float(mode[5:])*max(float(np.trace(K))/2,1e-8);b=np.linalg.solve(K+reg*np.eye(2),z.T@y[:,c]/len(X))
        beta[c]=b
    return mx,my,beta
def _mean(X,mx,my,beta):return my+np.einsum('nqc,cq->nc',X-mx,beta)
def train_operator(X,Y,mode):
    if mode not in MODES:raise ValueError('fixed candidate family')
    mx,my,beta=_coef(X,Y,mode);errors=[]
    for i in range(len(X)):
        take=np.arange(len(X))!=i;params=_coef(X[take],Y[take],mode);errors.append(Y[i]-_mean(X[i:i+1],*params)[0])
    sigma=np.maximum(np.sqrt(np.mean(np.asarray(errors)**2,axis=0)),.015)
    return tuple(map(frozen,(mx,my,beta,sigma)))
def probabilities(X,params):
    mx,my,beta,sigma=params;mu=_mean(X,mx,my,beta);neg=ndtr((-.05-mu)/sigma);low=ndtr((.05-mu)/sigma)
    return np.stack((neg,low-neg,1-low),axis=-1)
def _nll(P,Y):
    v=np.where(abs(Y)>=.05,np.sign(Y),0).astype(int)+1
    return -np.log(np.maximum(np.take_along_axis(P,v[...,None],axis=-1)[...,0],1e-12))
def _xy(X,query,target):
    return X[:,[ACTIONS.index(a)for a in query]],X[:,ACTIONS.index(target)]

@dataclass(frozen=True)
class GuardedCompositionReceipt:
    lease:str
    group:str
    query_pins:tuple
    active_channels:tuple
    probabilities:np.ndarray
    payload_pin:str
    inferred:bool=True
    execution_permitted:bool=False
class ChannelCompositionGuard:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable calibrated channel guard')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable calibrated channel guard')
        object.__delattr__(self,key)
    def __init__(self,owner,receipt,fit,cal,target,*,expected_graph,seed):
        if type(owner)is not RankedTransitionDiscovery or type(seed)is not int:raise ValueError('current ranked graph and fixed CAL split')
        with owner._lock:
            plan=compose_plan(owner,receipt,target,expected_graph=expected_graph);f,c=tuple(fit),tuple(cal);X,fg,fs,fc=profiles(f);C,cg,cs,cc=profiles(c)
            if fs!=owner._fit_sources or cs!=owner._cal_sources or len(cg)<8:raise ValueError('exact FIT/CAL manifests and >=8 CAL groups')
            x,y=_xy(X,plan.query,target);cx,cy=_xy(C,plan.query,target);models=tuple(train_operator(x,y,m)for m in MODES)
            order=np.random.default_rng(seed).permutation(len(C));a=order[:-4];b=order[-4:];pred=np.stack([probabilities(cx,p)for p in models]);loss=np.stack([_nll(p,cy)for p in pred]);chosen=loss[:,a].mean(1).argmin(0)
            selected=[];wins=[];gains=[]
            for j,k in enumerate(chosen):
                d=loss[0,b,j]-loss[k,b,j];win=int(np.count_nonzero(d>1e-12));gain=float(np.mean(d))
                selected.append(int(k)if k and win>=3 and gain>=.005 else 0);wins.append(win);gains.append(gain)
            self._owner=owner;self._receipt=receipt;self.plan=plan;self._fit_models=models;self._groups=fg|cg;self._sources=frozenset(fs)|frozenset(cs);self._content=fc|cc;self._chosen=tuple(map(int,chosen));self._selected=tuple(selected);self._wins=tuple(wins);self._gains=tuple(gains);self._lock=RLock()
            self._pin=_pin(('channel-composition-guard-v1',expected_graph,plan.pin(),seed,tuple(map(int,a)),tuple(map(int,b)),tuple(tuple(digest_array(x)for x in p)for p in models),self._chosen,self._selected,self._wins,self._gains));self._sealed=True
    def pin(self):return self._pin
    def _check(self,p):
        if p!=self._pin or not self._owner.verify(self._receipt,expected_lease=self.plan.graph):raise ValueError('current graph qualification required')
    def needs_query(self,*,expected_lease):
        with self._owner._lock,self._lock:
            self._check(expected_lease);return self.plan.query if any(self._selected)else ()
    def predict(self,group,measurements,*,expected_lease):
        with self._owner._lock,self._lock:
            self._check(expected_lease);rows=tuple(measurements);needed=self.plan.query if any(self._selected)else ()
            if type(group)is not str or not group or group in self._groups or tuple(p.action for p in rows if type(p)is MeasuredDelta)!=needed or len(rows)!=len(needed):raise ValueError('fresh held group and exact declared query')
            names=set();contents=set()
            for p in rows:
                p.validate()
                if p.group!=group or p.source in self._sources or p.content in self._content or p.source in names or p.content in contents:raise ValueError('independent held query content')
                names.add(p.source);contents.add(p.content)
            x=np.asarray([[p.values for p in rows]])if rows else np.zeros((1,2,6))
            y=np.stack([probabilities(x,p)[0]for p in self._fit_models]);out=frozen(y[np.asarray(self._selected),np.arange(6)][None])
            return GuardedCompositionReceipt(self._pin,group,tuple(p.pin()for p in rows),self._selected,out,digest_array(out))
    def verify(self,receipt,measurements,*,expected_lease):
        if type(receipt)is not GuardedCompositionReceipt or receipt.execution_permitted is not False or receipt.inferred is not True or receipt.lease!=self._pin:return False
        with self._owner._lock,self._lock:
            try:current=self.predict(receipt.group,measurements,expected_lease=expected_lease)
            except ValueError:return False
            return receipt.query_pins==current.query_pins and receipt.active_channels==current.active_channels and type(receipt.probabilities)is np.ndarray and receipt.probabilities.dtype==np.float64 and receipt.probabilities.shape==(1,6,3) and digest_array(receipt.probabilities)==receipt.payload_pin==current.payload_pin and np.array_equal(receipt.probabilities,current.probabilities)
