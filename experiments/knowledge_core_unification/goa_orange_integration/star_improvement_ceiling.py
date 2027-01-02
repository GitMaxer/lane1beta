"""Conservative bound on possible shared-query star improvement.

This is geometry of feasible simplex completions, not source authority.
Only observed candidate facets where q is missing may tighten the
independent difference bound. For each, max distance to simplex vertex
bounds the maximum possible contraction of the independent interval.
"""
import numpy as np
from .prepared_facet_metric import _validate

def improvement_ceiling(query,rows,*,weights=None):
    q=np.asarray(query,dtype=np.float64);x=np.asarray(rows,dtype=np.float64)
    if q.ndim!=2 or q.shape[1]!=3 or x.ndim!=3 or x.shape[1:]!=q.shape or not 1<=len(x)<=256 or not 1<=len(q)<=64:raise ValueError('bounded triadic ceiling')
    qk,_=_validate(q);xk,x=_validate(x)
    w=np.ones(len(q))if weights is None else np.asarray(weights,dtype=np.float64)
    if w.shape!=(len(q),)or not np.isfinite(w).all()or(w<=0).any()or(w>1e6).any():raise ValueError('positive fixed ceiling weights')
    return _known_ceiling(~qk,xk,x,w)

def _known_ceiling(qmissing,xknown,x,weights):
    """Call-local numeric kernel for already validated observed values."""
    # Conservative real max squared vertex distance, evaluated by fixed
    # row sums to remain shape independent; unknown entries never count.
    max_b=1+np.sum(x*x,axis=-1)-2*x.min(-1)
    return np.sum(np.where(qmissing[None,:]&xknown,max_b,0.)*weights,axis=-1)

def observed_ceiling(qmissing,rows,weights):
    # Private: G51 score validation has just checked the simplex domain.
    x=np.asarray(rows,dtype=np.float64);known=np.isfinite(x).all(-1)
    return _known_ceiling(qmissing,known,np.where(known[...,None],x,0.),weights)
