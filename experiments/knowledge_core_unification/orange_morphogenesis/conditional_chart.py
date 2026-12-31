"""M43 source-local conditional effect chart from real paired sensory states.
Unlike single rank-one deterministic effects, predict candidate conditional
mean delta from actual before-state. Fit/CAL choose among fixed local models;
lexical binding independent; no target class inside geometry Pair. Subject
variability remains uncertainty, not universal physical law.
"""
from dataclasses import dataclass,field,replace
import numpy as np
from .intervention_geometry import _pin,_point,_key,Observation,Prediction
from .revision_intervention import Pair


def _mat(rows):return np.asarray([r.before for r in rows]),np.asarray([r.delta() for r in rows])
def _loss(pred,delta):
    n=np.linalg.norm(delta,axis=1);err=np.linalg.norm(pred-delta,axis=1)/np.maximum(n,1e-8);cos=np.sum(pred*delta,axis=1)/np.maximum(np.linalg.norm(pred,axis=1)*n,1e-8)
    return float(np.mean(err)),float(np.mean(cos))

@dataclass(frozen=True)
class ConditionalChart:
    mode:str
    x:tuple
    meanx:tuple
    delta:tuple
    meand:tuple
    coef:tuple
    bandwidth:float
    radius:float
    evidence:tuple
    fit_cal_loss:float
    @property
    def identity(self):return _pin(('conditional-chart.v1',self.mode,self.x,self.meanx,self.delta,self.meand,self.coef,self.bandwidth,self.radius,self.evidence,self.fit_cal_loss))
    def predict_unchecked(self,x):
        x=np.asarray(x,float);X=np.asarray(self.x);mx=np.asarray(self.meanx);md=np.asarray(self.meand);D=np.asarray(self.delta)
        z=x[None,:] if x.ndim==1 else x
        if self.mode=='mean':p=np.repeat(md[None,:],len(z),axis=0)
        elif self.mode.startswith('ridge'):p=md+(z-mx)@(X-mx).T@np.asarray(self.coef)
        elif self.mode=='nearest':
            d=np.sum((z[:,None,:]-X[None,:,:])**2,axis=-1);p=D[np.argmin(d,axis=1)]
        elif self.mode=='rbf':
            d=np.sum((z[:,None,:]-X[None,:,:])**2,axis=-1);weights=np.exp(-(d-d.min(axis=1,keepdims=True))/self.bandwidth);weights/=weights.sum(axis=1,keepdims=True);p=weights@D
        else:raise ValueError('chart mode')
        return p[0] if x.ndim==1 else p
    def supported(self,x):return float(np.min(np.linalg.norm(np.asarray(self.x)-np.asarray(x),axis=1)))<=self.radius

@dataclass(frozen=True)
class ChartAlias:
    key:tuple
    chart:str
    evidence:tuple

@dataclass(frozen=True)
class ConditionalOwner:
    width:int
    charts:tuple=()
    aliases:tuple=()
    inventory:tuple=()
    retired:tuple=()
    epoch:int=0
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def __post_init__(self):
        if type(self.width)is not int or self.width not in (256,512):raise ValueError('width')
        if self.epoch==0 and not(self.charts or self.aliases or self.inventory or self.retired):object.__setattr__(self,'_seal',self.digest())
    def digest(self):return _pin(('conditional-owner.v1',self.width,self.epoch,tuple(a.identity for a in self.charts),tuple((a.key,a.chart,a.evidence) for a in self.aliases),self.inventory,self.retired))
    def current(self):return self._seal==self.digest()
    def _verify(self,p):
        if not self.current() or p!=self.digest():raise ValueError('trusted current conditional owner')
    def _append(self,rows,kind):
        if not rows or len(rows)>4096 or any(type(r)is not kind or len(r.before)!=self.width for r in rows):raise ValueError('bounded same-width source observations')
        groups={r.group for r in rows}
        if len(groups)!=len(rows) or groups.intersection(g for g,p in self.inventory):raise ValueError('independent source inventory')
        return tuple(sorted(self.inventory+tuple((r.group,r.digest()) for r in rows)))
    def active_charts(self):
        retired=set(self.retired);return tuple(c for c in self.charts if not retired.intersection(c.evidence))
    def active_aliases(self):
        ids={a.identity for a in self.active_charts()};retired=set(self.retired);return tuple(a for a in self.aliases if a.chart in ids and not retired.intersection(a.evidence))
    def acquire(self,fit,cal,*,expected_digest):
        self._verify(expected_digest);fr,cr=tuple(fit),tuple(cal)
        if min(len(fr),len(cr))<4:raise ValueError('independent source sets')
        inv=self._append(fr+cr,Pair);X,D=_mat(fr);Y,T=_mat(cr);mx=X.mean(0);md=D.mean(0);C=X-mx;K=C@C.T;scale=max(float(np.trace(K)/len(X)),1e-8)
        dist=np.linalg.norm(Y[:,None,:]-X[None,:,:],axis=-1).min(axis=1);radius=float(max(np.max(dist)*1.10,1e-8))
        distance2=np.sum((X[:,None,:]-X[None,:,:])**2,axis=-1);bandwidth=max(float(np.median(distance2[np.triu_indices(len(X),1)])),1e-8)
        data=lambda x:tuple(tuple(map(float,v)) for v in x);pins=tuple(sorted(r.digest() for r in fr+cr));base=(data(X),tuple(map(float,mx)),data(D),tuple(map(float,md)))
        proposals=[]
        for mode,coef in [('mean',()),('nearest',()),('rbf',())]+[(f'ridge:{v}',data(np.linalg.solve(K+np.eye(len(X))*v*scale,D-md))) for v in (.01,.1,1.)]:
            q=ConditionalChart(mode,*base,coef,bandwidth,radius,pins,0.);loss,cos=_loss(q.predict_unchecked(Y),T);proposals.append((loss,cos,replace(q,fit_cal_loss=loss)))
        loss,cos,best=min(proposals,key=lambda x:x[0]);active=self.active_charts()
        oldloss=min((_loss(c.predict_unchecked(Y),T)[0] for c in active),default=float('inf'))
        charts=self.charts
        # Mean CAL error bound is an explicit empirical quality target. Novelty
        # relative to old charts prevents merely adding another noisy copy.
        if loss<=.85 and cos>=.45 and oldloss-loss>.05 and len(charts)<64:charts=charts+(best,)
        return _issue(replace(self,charts=charts,inventory=inv,epoch=self.epoch+1))
    def bind(self,key,fit,cal,*,expected_digest,correction=False):
        self._verify(expected_digest);_key(key);fr,cr=tuple(fit),tuple(cal)
        if min(len(fr),len(cr))<3 or any(type(r)is not Observation or r.key!=key for r in fr+cr):raise ValueError('independent lexical observations')
        if any(a.key==key for a in self.aliases) and not correction:raise ValueError('explicit correction')
        inv=self._append(fr+cr,Observation);aliases=[a for a in self.aliases if a.key!=key];active=self.active_charts();X,D=_mat(fr);Y,T=_mat(cr)
        if active:
            losses=[_loss(c.predict_unchecked(X),D)[0] for c in active];i=int(np.argmin(losses));errors=[_loss(c.predict_unchecked(Y),T) for c in active];loss,cos=errors[i];rival=min((e for j,(e,s) in enumerate(errors) if j!=i),default=float('inf'))
            if loss<=.85 and cos>=.45 and rival-loss>.10:aliases.append(ChartAlias(key,active[i].identity,tuple(sorted(r.digest() for r in fr+cr))))
        return _issue(replace(self,aliases=tuple(sorted(aliases,key=lambda a:a.key)),inventory=inv,epoch=self.epoch+1))
    def revoke(self,group,*,expected_digest):
        self._verify(expected_digest);p=dict(self.inventory).get(group)
        if p is None or p in self.retired:raise ValueError('unknown/dead evidence')
        return _issue(replace(self,retired=tuple(sorted(self.retired+(p,))),epoch=self.epoch+1))
    def predict(self,key,before,*,expected_digest,strict=True):
        if not self.current() or self.digest()!=expected_digest:return Prediction('foreign_generation',None)
        _key(key);_point(before)
        if len(before)!=self.width or type(strict)is not bool:raise ValueError('bounded before-state')
        table={a.key:a for a in self.active_aliases()};charts={c.identity:c for c in self.active_charts()}
        if key not in table:return Prediction('unknown',None)
        a=table[key];c=charts[a.chart]
        if strict and not c.supported(before):return Prediction('uncertain',None)
        v=c.predict_unchecked(before);return Prediction('candidate',tuple(map(float,v)),tuple(sorted(set(a.evidence+c.evidence))))


def _issue(owner):object.__setattr__(owner,'_seal',owner.digest());return owner
