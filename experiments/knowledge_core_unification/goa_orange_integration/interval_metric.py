"""Interval-censored outcome metric; do not turn an interval into a fact.

Fit positive weights with squared distance to the observed interval, plus
ridge to the unchanged prior weights. A whole interval yields zero loss;
midpoint regression is a clearly labeled numerical control only. Exact HKB
witness binding happens at the separate adapter, not here.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from ..goa_orange_geometry.geometry import EffectBatch,ProductChart,ContextMetric,_contexts,_finite,_readonly,_ids

@dataclass(frozen=True,eq=False)
class IntervalOutcomeBatch:
    left:np.ndarray
    right:np.ndarray
    context:np.ndarray
    low:np.ndarray
    high:np.ndarray
    evidence_ids:tuple[str,...]
    source_groups:tuple[str,...]
    source_version:str

    def __post_init__(self):
        x,y,c,l,h=(_finite(v,n)for v,n in zip((self.left,self.right,self.context,self.low,self.high),('left','right','context','low','high')))
        n=len(x)
        if x.ndim!=2 or y.shape!=x.shape or not n or c.ndim!=2 or c.shape[0]!=n or c.shape[1]==0 or l.shape!=(n,) or h.shape!=(n,) or np.any(l<0) or np.any(h<l):raise ValueError('typed nonnegative intervals and paired coordinates required')
        _contexts(c,c.shape[1]);e=_ids(self.evidence_ids);g=tuple(self.source_groups)
        if len(e)!=n or len(g)!=n or not all(type(v)is str and v for v in g) or not isinstance(self.source_version,str)or not self.source_version:raise ValueError('exact source identities required')
        for k,v in zip(('left','right','context','low','high'),(x,y,c,l,h)):object.__setattr__(self,k,_readonly(v))
        object.__setattr__(self,'evidence_ids',e);object.__setattr__(self,'source_groups',g)

    def group_weights(self):
        _,inv,count=np.unique(self.source_groups,return_inverse=True,return_counts=True);return 1./count[inv]

    def midpoint_diagnostic(self):
        return EffectBatch(self.left,self.right,self.context,self.low+(self.high-self.low)/2.,self.evidence_ids,self.source_groups,self.source_version)


def interval_residual(pred,low,high):
    p,l,h=np.broadcast_arrays(_finite(pred,'prediction'),_finite(low,'low'),_finite(high,'high'))
    if np.any(h<l):raise ValueError('invalid interval')
    return np.where(p<l,p-l,np.where(p>h,p-h,0.))


def score(model,batch):
    p=model.squared_distance(batch.left,batch.right,batch.context,source_version=batch.source_version)
    r=interval_residual(p,batch.low,batch.high)
    return float(np.sqrt(np.average(r*r,weights=batch.group_weights())))


def fit_interval(chart,batch,*,ridge=.0001,floor=1e-5):
    if type(chart)is not ProductChart or type(batch)is not IntervalOutcomeBatch or not np.isfinite(ridge)or ridge<=0 or not np.isfinite(floor)or floor<=0:raise ValueError('typed bounded positive fit required')
    feat=chart.squared_components(batch.left,batch.right);design=(batch.context[:,:,None]*feat[:,None,:]).reshape(len(feat),-1)
    w=batch.group_weights();dw=design*np.sqrt(w)[:,None]
    if np.linalg.matrix_rank(dw)<design.shape[1]:raise ValueError('unidentified interval weights')
    for i in range(batch.context.shape[1]):
        if len({g for g,v in zip(batch.source_groups,batch.context[:,i])if v>0})<2:raise ValueError('insufficient independent context evidence')
    initial=np.ones(design.shape[1]);
    def obj(v):
        err=interval_residual(design@v,batch.low,batch.high);delta=v-initial
        return .5*(np.dot(w,err*err)+ridge*(delta@delta)),design.T@(w*err)+ridge*delta
    fit=minimize(obj,initial,method='L-BFGS-B',jac=True,bounds=[(floor,None)]*len(initial),options={'ftol':1e-15,'gtol':1e-11,'maxiter':5000,'maxls':50})
    val,grad=obj(fit.x);pg=np.where((fit.x<=floor+1e-10)&(grad>0),0.,grad)
    if not np.isfinite(val)or not np.isfinite(fit.x).all()or np.any(fit.x<floor)or np.max(np.abs(pg))>1e-7*max(1.,np.max(np.abs(design.T@(w*batch.high)))):raise ValueError('interval optimizer did not qualify KKT residual')
    return ContextMetric(chart,fit.x.reshape(batch.context.shape[1],-1),batch.source_version,batch.evidence_ids,floor)
