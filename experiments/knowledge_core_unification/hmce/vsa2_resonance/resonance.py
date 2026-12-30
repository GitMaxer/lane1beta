"""Frozen group-fit cross-view and native-VSA transports; no token scores.

Readout is a proposal only. The base chart and its known mask are never
rewritten. Learning targets here are observed coordinates/actual sensor
vectors from fit groups, not language response token IDs.
"""
from dataclasses import dataclass
import numpy as np
from .space import State, groups, digest, PIN, frozen, D


def _ridge(x,y,alpha):
    # Dual form efficient for small observation groups in wider spaces.
    return x.T@np.linalg.solve(x@x.T+np.eye(len(x))*alpha,y)


@dataclass(frozen=True,eq=False)
class Readout:
    proposal:np.ndarray
    known:np.ndarray
    delta:np.ndarray
    sdr:np.ndarray
    source_sha:str
    width:int
    @property
    def execution_permitted(self):return False


@dataclass(frozen=True,eq=False)
class CrossView:
    coefficients:np.ndarray
    support:np.ndarray
    observed_features:np.ndarray
    version:str
    def project(self,state,width,*,budget=8):
        if type(state) is not State or width not in (256,512) or type(budget) is not int or not 1<=budget<=64:raise ValueError('readout input')
        s=state.narrow(width);x=s.values[1:].reshape(-1);k=s.known[1:].reshape(-1)
        valid=(self.support>=4)&((self.observed_features&k[None]).sum(1)>0)
        proposal=np.clip(self.coefficients@x,-1,1);proposal[~valid]=0
        # No missing fact materialized: delta is only on already-known base axes.
        actionable=valid&s.known[0];delta=np.where(actionable,proposal-s.values[0],0.)
        # Fixed budget, tie abstention at an unresolved boundary (no index-based decision).
        sdr=np.zeros(D,bool);a=np.flatnonzero(actionable& (abs(delta)>1e-8))
        if len(a)<=budget:sdr[a]=True
        else:
            threshold=np.sort(abs(delta[a]))[-budget];sdr[a[abs(delta[a])>threshold+1e-8]]=True
            tied=a[np.abs(abs(delta[a])-threshold)<=1e-8]
            if len(tied)<=budget-int(sdr.sum()):sdr[tied]=True
        return Readout(frozen(proposal,np.float32),frozen(valid,np.bool_),frozen(delta,np.float32),frozen(sdr,np.bool_),s.sha,width)


def learn_crossview(rows,alpha=.25):
    if type(alpha) not in (int,float) or not np.isfinite(alpha) or alpha<=0:raise ValueError('positive finite ridge')
    gs=list(groups(rows));coef=np.zeros((D,7*D));n=np.zeros(D,np.int16);observed=np.zeros((D,7*D),bool)
    for j in range(D):
        x=[];y=[];m=[]
        for group,ss in gs:
            v=[s for s in ss if s.known[0,j] and s.known[1:].any()]
            if not v:continue
            x.append(np.mean([s.values[1:].reshape(-1) for s in v],axis=0));y.append(np.mean([s.values[0,j] for s in v]));m.append(np.any([s.known[1:].reshape(-1) for s in v],axis=0))
        n[j]=len(x)
        if len(x)>=4:
            X=np.asarray(x,float);coef[j]=_ridge(X,np.asarray(y),alpha);observed[j]=np.any(m,axis=0)
    version=digest(PIN,'crossview',coef.tobytes(),n.tobytes(),observed.tobytes(),tuple((g,tuple(s.sha for s in ss)) for g,ss in gs))
    return CrossView(frozen(coef,np.float64),frozen(n,np.int16),frozen(observed,np.bool_),version)


@dataclass(frozen=True,eq=False)
class Transport:
    """Independent learned map from semantic proposal coordinates to raw VSA space."""
    coefficients:np.ndarray
    support:np.ndarray
    version:str
    def project(self,s,width,*,feedback=None):
        if type(s) is not State or width not in (64,256,512):raise ValueError('transport input')
        q=s.narrow(width);x=q.values.copy();k=q.known
        if feedback is not None:
            if type(feedback) is not Readout or feedback.source_sha!=q.sha or feedback.width!=width:
                raise ValueError('feedback is bound to the exact observed state and width')
            x[0]=np.clip(x[0]+.25*np.where(feedback.sdr&k[0],feedback.delta,0.),-1,1)
        if not (k.reshape(-1)&self.support).any():return None
        y=x.reshape(-1)@self.coefficients;n=np.linalg.norm(y)
        return None if n<1e-8 else frozen(y/n,np.float32)


def learn_transport(rows,alpha=1.):
    """Rows: declared independent group, state, actual native input vector.
    Same-group examples are equally weighted, duplicates don't add leverage.
    """
    if not isinstance(rows,(list,tuple)) or not 4<=len(rows)<=4096 or type(alpha) not in (int,float) or not np.isfinite(alpha) or alpha<=0:raise ValueError('bounded fit set and positive finite ridge')
    gs={}
    for g,s,v in rows:
        if type(g) is not str or not g or type(s) is not State:raise ValueError('transport row')
        v=np.asarray(v,dtype=np.float64)
        if v.shape!=(D,) or not np.isfinite(v).all() or np.linalg.norm(v)<1e-8:raise ValueError('measured nonzero native observation')
        v=v/np.linalg.norm(v);bucket=gs.setdefault(g,{});key=digest(s.values.tobytes(),s.known.tobytes(),v.tobytes())
        if key not in bucket or s.sha<bucket[key][0].sha:bucket[key]=(s,v)
    if len(gs)<4:raise ValueError('four fit groups required')
    x=[];y=[];m=[]
    for g in sorted(gs):
        v=[gs[g][key] for key in sorted(gs[g])];x.append(np.mean([s.values.reshape(-1) for s,_ in v],0));y.append(np.mean([a for _,a in v],0));m.append(np.any([s.known.reshape(-1) for s,_ in v],0))
    coef=_ridge(np.asarray(x,float),np.asarray(y,float),alpha);support=np.any(m,axis=0)
    version=digest(PIN,'native_transport',coef.tobytes(),support.tobytes(),tuple((g,tuple((key,v[key][0].sha) for key in sorted(v))) for g,v in sorted(gs.items())))
    return Transport(frozen(coef,np.float64),frozen(support,np.bool_),version)
