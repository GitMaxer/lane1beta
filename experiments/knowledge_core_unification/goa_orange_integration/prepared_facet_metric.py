"""Small call-local numerical plan for exact G49 facet distances.
No HKB data/authority cache; validates every newly observed candidate array.
"""
import numpy as np

def _validate(a):
    known=np.isfinite(a).all(-1);missing=np.isnan(a).all(-1)
    if not (known|missing).all() or (a[known]<0).any() or (a[known]>1).any() or not np.allclose(a[known].sum(-1),1.,rtol=0,atol=1e-10):
        raise ValueError('observed probability simplex or wholly missing facet required')
    return known,np.where(known[...,None],a,0.)

class PreparedFacetMetric:
    __slots__=('_q','_known','_weights','_bound_q','_pad')
    def __init__(self,query,weights=None):
        q=np.asarray(query,dtype=np.float64)
        if q.ndim!=2 or q.shape[1]!=3 or not 1<=len(q)<=64:raise ValueError('bounded triadic query')
        self._known,self._q=_validate(q)
        self._weights=np.ones(len(q))if weights is None else np.array(weights,dtype=np.float64,copy=True)
        if self._weights.shape!=(len(q),)or not np.isfinite(self._weights).all()or(self._weights<=0).any()or(self._weights>1e6).any():raise ValueError('positive bounded diagonal weights')
        self._bound_q=1+np.sum(self._q*self._q,axis=-1)-2*self._q.min(axis=-1)
        self._pad=1e-8*np.sum(self._weights)
        for a in (self._known,self._q,self._weights,self._bound_q):a.flags.writeable=False
    @property
    def numeric_nbytes(self):
        return self._q.nbytes+self._known.nbytes+self._weights.nbytes+self._bound_q.nbytes+8
    def evaluate(self,rows):
        x=np.asarray(rows,dtype=np.float64)
        if x.ndim!=3 or x.shape[1:]!=self._q.shape or not len(x):raise ValueError('bounded triadic candidate array')
        xk,x=_validate(x);both=self._known[None,:]&xk
        sq=np.sum((x-self._q)**2,axis=-1);bound_x=1+np.sum(x*x,axis=-1)-2*x.min(axis=-1)
        upper=np.where(both,sq,np.where(self._known[None,:],self._bound_q,np.where(xk,bound_x,2.)))
        lower=np.where(both,sq,0.)
        lo=lower@self._weights;hi=upper@self._weights
        return np.maximum(0.,lo-self._pad),hi+self._pad,both.sum(-1)
