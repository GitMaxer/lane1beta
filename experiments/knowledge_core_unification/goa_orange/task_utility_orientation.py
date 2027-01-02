"""Controlled randomized task-utility orientation; numerical candidates only."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from scipy.optimize import least_squares
from .benchmark_wisdm_interspace import weights

def _check(x,a,g,y,groups):
    x,a,g,y,groups=map(np.asarray,(x,a,g,y,groups))
    n=len(x)
    if x.shape!=(n,2)or a.shape!=(n,2)or g.shape!=(n,2)or y.shape!=(n,)or groups.shape!=(n,)or len(set(groups))<3 or not all(np.isfinite(v).all()for v in(x,a,g,y)):raise ValueError('explicit independent intervention FIT rows')
    return x,a,g,y,groups

def _features(x,a,g,kind):
    x,a,g=map(np.asarray,(x,a,g));v=np.einsum('ni,nj->nij',a,g).reshape(-1,4)
    if kind=='direct_const':return v
    if kind=='direct_context':return np.einsum('ni,nj->nij',np.column_stack((np.ones(len(x)),x)),v).reshape(-1,12)
    raise ValueError('explicit utility feature map')

def _rotate(x,a,g,param):
    theta=param[0]+x@param[1:3];c,s=np.cos(theta),np.sin(theta);u=np.column_stack((c*a[:,0]-s*a[:,1],s*a[:,0]+c*a[:,1]));return param[3]*np.sum(g*u,axis=1)

@dataclass(frozen=True)
class UtilityModel:
    kind:str
    param:np.ndarray
    alpha:float=0.
    execution_permitted:bool=field(default=False,init=False)
    @property
    def model_bytes(self):return self.param.nbytes
    @property
    def digest(self):return sha256(repr((self.kind,self.alpha,self.param.shape)).encode()+self.param.tobytes()).hexdigest()
    def predict(self,x,a,g):
        x,a,g=map(np.asarray,(x,a,g))
        if x.ndim!=2 or x.shape[1]!=2 or a.shape!=x.shape or g.shape!=x.shape or not all(np.isfinite(v).all()for v in(x,a,g)):raise ValueError('explicit candidate descriptors')
        if self.kind=='rotor':return _rotate(x,a,g,self.param)
        return _features(x,a,g,self.kind)@self.param

def _ridge(x,a,g,y,groups,kind,alpha):
    z=_features(x,a,g,kind);w=weights(groups);return UtilityModel(kind,np.linalg.solve(z.T@(w[:,None]*z)+alpha*np.eye(z.shape[1]),z.T@(w*y)),float(alpha))

def fit_utility(x,a,g,y,groups,kind='rotor'):
    x,a,g,y,groups=_check(x,a,g,y,groups);w=weights(groups)
    if kind=='rotor':
        # Learned from observed randomized scalar utility only, no simulator
        # parameters or full counterfactual outcomes. Fixed multi-start.
        res=[]
        for t in (0.,-np.pi/2,np.pi/2,np.pi):
            def fun(p):return np.r_[np.sqrt(w)*(_rotate(x,a,g,p)-y),.005*p[1:3]]
            f=least_squares(fun,np.array([t,0.,0.,.6]),bounds=([-2*np.pi,-3.,-3.,0.],[2*np.pi,3.,3.,3.]),max_nfev=200)
            res.append((float(fun(f.x)@fun(f.x)),f.x))
        return UtilityModel(kind,np.ascontiguousarray(min(res,key=lambda v:v[0])[1]))
    scores=[]
    for alpha in (.0001,.001,.01,.1):
        err=[]
        for u in sorted(set(groups)):
            m=groups!=u;f=_ridge(x[m],a[m],g[m],y[m],groups[m],kind,alpha);err.append(float(np.mean((f.predict(x[~m],a[~m],g[~m])-y[~m])**2)))
        scores.append((float(np.mean(err)),alpha))
    return _ridge(x,a,g,y,groups,kind,min(scores)[1])

def fit_vector_effect(x,a,g,delta,groups):
    # Strong same-parameter full interaction control uses extra observed
    # vector outcomes, not just observed task utility. 12 coefficients.
    x,a,g,delta,groups=map(np.asarray,(x,a,g,delta,groups));n=len(x);z=np.einsum('ni,nj->nij',np.column_stack((np.ones(n),x)),a).reshape(n,6)
    def fit(mask,alpha):
        Z=z[mask];w=weights(groups[mask]);return np.linalg.solve(Z.T@(w[:,None]*Z)+alpha*np.eye(6),Z.T@(w[:,None]*delta[mask]))
    scores=[]
    for alpha in (.0001,.001,.01,.1):
        e=[]
        for u in sorted(set(groups)):
            m=groups!=u;M=fit(m,alpha);e.append(float(np.mean((np.sum((z[~m]@M)*g[~m],axis=1)-np.sum(delta[~m]*g[~m],axis=1))**2)))
        scores.append((float(np.mean(e)),alpha))
    W=fit(np.ones(n,bool),min(scores)[1]);return UtilityModel('direct_context',W.reshape(3,2,2).reshape(-1),min(scores)[1])

@dataclass(frozen=True)
class TableUtility:
    entries:tuple
    fallback:UtilityModel
    @property
    def model_bytes(self):return self.fallback.model_bytes+len(self.entries)*64 # 6 float keys + mean + count, explicit
    def predict(self,x,a,g):
        y=self.fallback.predict(x,a,g);table=dict((k,v)for k,v,_ in self.entries)
        for i,k in enumerate(np.column_stack((x,a,g))):
            y[i]=table.get(tuple(map(float,k)),y[i])
        return y

def fit_table(x,a,g,y,groups,cap,*,strong_fallback=False):
    # Exact observed context/action/goal table, group-balanced mean;
    # empty/unseen key uses explicit compact direct fallback, not guessed fact.
    f=fit_utility(x,a,g,y,groups,'direct_context'if strong_fallback else'direct_const');slots=max(0,(cap-f.model_bytes)//64);entries=[];keys=np.column_stack((x,a,g))
    for k in sorted(set(map(tuple,keys))):
        m=np.all(keys==k,axis=1);ng=len(set(groups[m]));entries.append((tuple(map(float,k)),float(weights(groups[m])@y[m]),ng))
    e=tuple(sorted(entries,key=lambda v:(-v[2],v[0]))[:slots]);return TableUtility(e,f)

def calibrate_utility(model,x,a,g,y,groups):
    if len(set(groups))<2:raise ValueError('independent CAL groups')
    pred=model.predict(x,a,g);w=weights(groups);loss=float(w@((pred-y)**2));mean=float(w@y);baseline=float(w@((mean-y)**2));return loss,1-loss/max(baseline,1e-12)

def choose_action(model,x,g,actions):
    actions=np.asarray(actions,float);x=np.asarray(x,float);g=np.asarray(g,float)
    if actions.ndim!=2 or actions.shape[1]!=2 or len(actions)<2 or len({tuple(v)for v in actions})!=len(actions):raise ValueError('explicit distinct candidate actions')
    n=len(x);m=len(actions);s=model.predict(np.repeat(x,m,axis=0),np.tile(actions,(n,1)),np.repeat(g,m,axis=0)).reshape(n,m)
    return np.argmax(s,axis=1),s

def protect_choices(old,new,x,g,actions):
    """Finite explicit old-decision guard, not a proof over all old states."""
    if type(old)is not UtilityModel or type(new)is not UtilityModel or old.kind!='rotor'or new.kind!='rotor':raise ValueError('explicit bounded rotor update')
    previous,_=choose_action(old,x,g,actions)
    delta=new.param-old.param;delta=delta.copy();delta[0]=(delta[0]+np.pi)%(2*np.pi)-np.pi
    for fraction in (1.,.75,.5,.25,.125,0.):
        f=UtilityModel('rotor',old.param+fraction*delta)
        choice,_=choose_action(f,x,g,actions)
        if np.array_equal(previous,choice):return f,fraction
    raise AssertionError('zero update must preserve explicit old choices')
