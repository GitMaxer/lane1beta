"""I-27: bounded local diagnostic alignment using authentic remembered cue IDs.
No host mutation, labels, output head, clock, or cross-source mixing.
Cue authenticity and time of acquisition are the caller's responsibility.
"""
from dataclasses import dataclass
import numpy as np


def _matrix(x, width):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=width or not len(a) or not np.isfinite(a).all() or np.any(np.abs(a)>8):
        raise ValueError('finite normalized features in [-8,8] required')
    return a


def _context(c,n,zones):
    a=np.asarray(c,dtype=np.float64)
    if a.shape!=(n,zones,2) or not np.isfinite(a).all() or np.any((a<0)|(a>1)):
        raise ValueError('ATP/ADO context [samples,zones,2] in [0,1] required')
    return a


def _readonly(a):
    a=np.array(a,copy=True);a.setflags(write=False);return a


class ReferenceBank:
    def __init__(self,width,capacity=32):
        if type(width) is not int or width<1 or type(capacity) is not int or not 1<=capacity<=128:
            raise ValueError('invalid reference budget')
        self.width=width;self.capacity=capacity;self._refs={};self._frozen=False
    def remember(self,cue,feature):
        if self._frozen or type(cue) is not int or cue<0 or cue in self._refs or len(self._refs)>=self.capacity:
            raise ValueError('duplicate cue, frozen bank or exhausted budget')
        a=_matrix(np.asarray(feature)[None,:],self.width)[0];self._refs[cue]=_readonly(a)
    def freeze(self):
        if not self._refs:raise ValueError('empty bank')
        self._frozen=True
    def targets(self,ids):
        if not self._frozen or not ids or any(type(k) is not int or k not in self._refs for k in ids):
            raise ValueError('unknown cue or unfrozen reference bank')
        return np.stack([self._refs[k] for k in ids])
    @property
    def payload_bytes(self):return sum(x.nbytes for x in self._refs.values())


def _design(x,c,feature_zones,contextual):
    a=c[:,feature_zones,:]-.5
    terms=[np.ones_like(x),x]
    if contextual:terms.extend((a[:,:,0],a[:,:,1],x*a[:,:,0],x*a[:,:,1]))
    return np.stack(terms,axis=-1)


@dataclass(frozen=True)
class LocalContextMap:
    coefficients: np.ndarray
    feature_zones: np.ndarray
    low: np.ndarray
    high: np.ndarray
    contextual: bool
    max_delta: float
    margin: float
    def transform(self,features,contexts,*,return_support=False):
        x=_matrix(features,len(self.feature_zones));c=_context(contexts,len(x),len(self.low))
        design=_design(x,c,self.feature_zones,self.contextual)
        delta=np.clip(np.einsum('ndp,dp->nd',design,self.coefficients),-self.max_delta,self.max_delta)
        ok=((c>=self.low-self.margin)&(c<=self.high+self.margin)).all(axis=2)[:,self.feature_zones] if self.contextual else np.ones_like(x,dtype=bool)
        out=np.clip(x+np.where(ok,delta,0.),-8,8)
        return (out,ok) if return_support else out
    @property
    def payload_bytes(self):return sum(v.nbytes for v in (self.coefficients,self.feature_zones,self.low,self.high))


def fit_context(bank,ids,features,contexts,feature_zones,*,contextual=True,ridge=2.,max_delta=2.,margin=.1,max_rows=128):
    if type(contextual) is not bool or not np.isfinite(ridge) or ridge<=0 or not np.isfinite(max_delta) or not 0<max_delta<=8 or not np.isfinite(margin) or not 0<=margin<=1 or type(max_rows) is not int or not 1<=max_rows<=128:
        raise ValueError('invalid adaptation policy')
    x=_matrix(features,bank.width);ids=list(ids)
    if len(ids)!=len(x) or len(x)>max_rows:raise ValueError('calibration row budget or IDs mismatch')
    y=bank.targets(ids);z=np.asarray(feature_zones)
    if z.shape!=(bank.width,) or not np.issubdtype(z.dtype,np.integer) or np.any(z<0) or not np.array_equal(np.unique(z),np.arange(int(z.max())+1)):
        raise ValueError('contiguous zone mapping required')
    c=_context(contexts,len(x),int(z.max())+1);a=_design(x,c,z,contextual)
    # Independent tiny ridge systems per feature; no cross-feature weights.
    gram=np.einsum('ndp,ndq->dpq',a,a);rhs=np.einsum('ndp,nd->dp',a,y-x)
    coef=np.linalg.solve(gram+ridge*np.eye(a.shape[2]),rhs[...,None])[...,0]
    if not np.isfinite(coef).all():raise ValueError('invalid coefficients')
    return LocalContextMap(_readonly(coef),_readonly(z),_readonly(c.min(0)),_readonly(c.max(0)),contextual,max_delta,margin)
