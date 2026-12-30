"""Detached prospective target-blind staged acquisition.
No target/output/role enters selection, fit, or certificate. The certificate is
an empirical local admission to a predicted response, NOT a mathematical
error guarantee, measured action, source identity proof or runtime policy.
All arrays float64; source/state scope is explicit and exact strings here.
"""
from dataclasses import dataclass
import numpy as np
from itertools import combinations

DETECT=0.001
RADIUS=.55
MAX_VALID_REL=.25
MAX_SPAN_REL=.20
MAX_RESPONSE_DISTANCE=.45

def require(test,msg):
    if not test:raise ValueError(msg)

def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=float)**2)))
def normalized_action(a):
    x=np.asarray(a,dtype=np.float64)
    require(x.ndim==1 and x.size>0 and np.isfinite(x).all(),"finite action")
    n=np.linalg.norm(x)
    require(abs(n-1.)<=1e-12,"equal-dose normalized shell")
    return x

def rowspace(y):
    _,s,V=np.linalg.svd(y,full_matrices=False)
    return V[s>max(y.shape)*np.finfo(float).eps*s[0]]

def span_rel(V,g):
    return rms(g-(g@V.T)@V)/max(rms(g),1e-30)

def select(prior,ids,n,mode):
    """Prior states known only; index inventory frozen before this call."""
    require(mode in ("amplitude","direction") and 0<n<=len(ids),"selection")
    Y=np.asarray(prior,dtype=np.float64)[list(ids)]
    require(Y.ndim==2 and np.isfinite(Y).all(),"prior response evidence")
    if mode=="direction":Y=Y/np.maximum(np.linalg.norm(Y,axis=1,keepdims=True),1e-30)
    picked=[]
    for _ in range(n):
        V=rowspace(Y[picked])if picked else None
        values=[-1. if i in picked else np.linalg.norm(y if V is None else y-(y@V.T)@V)for i,y in enumerate(Y)]
        picked.append(int(np.argmax(values)))
    return tuple(ids[i]for i in picked)

@dataclass(frozen=True)
class Evidence:
    scope:str
    action_id:int
    action:np.ndarray
    response:np.ndarray

def evidence(scope,action_id,action,response):
    require(type(scope)is str and bool(scope) and type(action_id)is int and action_id>=0,"scope/id")
    u=normalized_action(action).copy();y=np.asarray(response,dtype=np.float64).copy()
    require(y.ndim==1 and y.size>0 and np.isfinite(y).all(),"finite response")
    u.flags.writeable=False;y.flags.writeable=False
    return Evidence(scope,action_id,u,y)

class StagedLocal:
    """Fixed fit; independent validation never alters coefficients or thresholds."""
    def __init__(self,scope,fit,validators,budget):
        require(type(scope)is str and bool(scope),"scope")
        require(type(budget)is int and 2<=len(fit)<=budget<=64 and len(fit)+len(validators)<=budget,"acquisition budget")
        # Own copies of actual input; caller mutation cannot change this instance.
        require(all(type(e)is Evidence for e in (*fit,*validators)),"typed evidence")
        allrows=[evidence(e.scope,e.action_id,e.action,e.response)for e in (*fit,*validators)]
        require(all(e.scope==scope for e in allrows),"same scope")
        require(len({e.action_id for e in allrows})==len(allrows),"independent IDs")
        require(all(not np.array_equal(a.action,b.action)for a,b in combinations(allrows,2)),"distinct actions")
        self.fit=tuple(allrows[:len(fit)]);self.validators=tuple(allrows[len(fit):]);self.scope=scope
        self.U=np.stack([e.action for e in self.fit]);Y=np.stack([e.response for e in self.fit])
        require(all(e.action.shape==self.U[0].shape and e.response.shape==Y[0].shape for e in allrows),"same shape")
        self.W=np.linalg.solve(self.U.T@self.U+1e-6*np.eye(self.U.shape[1]),self.U.T@Y)
        self.V=rowspace(Y)
        self._checks=tuple(self._validate(v)for v in self.validators)

    def predict(self,u):
        u=normalized_action(u)
        require(u.shape==self.U[0].shape,"action dimension")
        return u@self.W

    def _local(self,u):
        return int(np.count_nonzero(np.linalg.norm(self.U-u,axis=1)<=RADIUS))

    def _validate(self,v):
        p=self.predict(v.action);n=rms(v.response);err=rms(p-v.response)/max(n,1e-30)
        span=span_rel(self.V,v.response)
        return dict(id=v.action_id,measured_rms=n,relative_error=err,span_relative=span,
            qualified=bool(n>=DETECT and self._local(v.action)>=2 and err<=MAX_VALID_REL and span<=MAX_SPAN_REL))

    def evaluate(self,scope,action_id,u):
        require(scope==self.scope and type(action_id)is int and action_id>=0,"same query scope/id")
        u=normalized_action(u)
        p=self.predict(u);n=rms(p)
        novel=all(action_id!=e.action_id and not np.array_equal(u,e.action)for e in (*self.fit,*self.validators))
        local=self._local(u)
        certs=[]
        for v,c in zip(self.validators,self._checks):
            if c["qualified"] and np.linalg.norm(u-v.action)<=RADIUS and rms(p-v.response)/max(rms(v.response),n,1e-30)<=MAX_RESPONSE_DISTANCE:
                certs.append(v.action_id)
        # Two independent action witnesses, not duplicate sightings of one.
        geometry=bool(novel and n>=DETECT and local>=2)
        accepted=bool(geometry and len(certs)>=2)
        return p,dict(accepted=accepted,geometry_only=geometry,novel=novel,predicted_rms=n,
                     local_fit=local,validators=certs,validation_checks=self._checks)

def measure_case(U,prior,actual,scope,fit_mode,budget,held,validation_pool,staged):
    require(len(set(held))==len(held) and len(set(validation_pool))==len(validation_pool) and not set(held)&set(validation_pool),"disjoint splits")
    require(len(U)==len(prior)==len(actual),"inventory")
    V=tuple(validation_pool)if staged else ()
    available=tuple(i for i in range(len(U))if i not in held and i not in V)
    fit=select(prior,available,budget-len(V),fit_mode)
    # Reveal only selected fit and predetermined validation measurement values.
    F=[evidence(scope,i,U[i],actual[i])for i in fit];C=[evidence(scope,i,U[i],actual[i])for i in V]
    model=StagedLocal(scope,F,C,budget)
    results=[]
    for i in held:
        p,c=model.evaluate(scope,i,U[i])
        # Outcome consulted only after query decision, never used to fit/gate.
        g=actual[i];n=rms(g);rel=rms(p-g)/max(n,1e-30)
        results.append(dict(id=i,accepted=c["accepted"],geometry=c["geometry_only"],novel=c["novel"],
            actual_rms=n,relative=rel,actual_good=bool(n>=DETECT and rel<=MAX_VALID_REL),local_fit=c["local_fit"],
            validators=c["validators"]))
    return dict(fit=fit,validation=V,budget=len(F)+len(C),checks=model._checks,results=results)

def tests():
    a=np.array([1.,0.]);b=np.array([np.cos(.2),np.sin(.2)])
    c=np.array([np.cos(-.1),np.sin(-.1)]);d=np.array([np.cos(.1),np.sin(.1)])
    q=np.array([np.cos(.05),np.sin(.05)])
    y=lambda x:np.r_[x,x]*.04
    F=[evidence("s",i,u,y(u))for i,u in enumerate([a,b])]
    V=[evidence("s",i+2,u,y(u))for i,u in enumerate([c,d])]
    m=StagedLocal("s",F,V,4);p,r=m.evaluate("s",4,q);assert r["accepted"] and rms(p-y(q))<1e-6
    m0=StagedLocal("s",F,[],4);assert not m0.evaluate("s",4,q)[1]["accepted"]
    assert not m.evaluate("s",4,a)[1]["accepted"]
    assert not m.evaluate("s",4,-a)[1]["accepted"]
    assert not m.evaluate("s",0,q)[1]["accepted"]
    bad=V.copy();bad[0]=evidence("s",2,c,-y(c));assert not StagedLocal("s",F,bad,4).evaluate("s",4,q)[1]["accepted"]
    for fn in (lambda:StagedLocal("wrong",F,V,4),lambda:StagedLocal("s",F,V,3),
               lambda:StagedLocal("s",F,[F[0]],4),lambda:StagedLocal("s",F,[evidence("s",3,a,y(a))],4),
               lambda:m.evaluate("wrong",4,q),lambda:m.evaluate("s",4,q*2)):
        try:fn()
        except ValueError:pass
        else:raise AssertionError("fail closed")
    z=F[0].response;z.flags.writeable=True;z[:]=1.;assert np.array_equal(m.predict(q),p)
    assert select(np.eye(4),(0,1,2),2,"direction")== (0,1)
    return 14
