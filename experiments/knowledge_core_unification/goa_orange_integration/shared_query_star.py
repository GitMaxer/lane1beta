"""One-to-many exact shared-query difference bounds, O(ND) not O(N²D)."""
import numpy as np
from .prepared_facet_metric import _validate

def upper_star(query,incumbent,candidates,*,weights=None,self_index=None):
    """U[j] bounds d(query,incumbent)-d(query,candidate j).
    The unknown query is shared. Unknown candidate facets are independent
    except the explicitly declared self_index (same candidate variable).
    """
    q=np.asarray(query,dtype=np.float64);a=np.asarray(incumbent,dtype=np.float64);b=np.asarray(candidates,dtype=np.float64)
    if q.ndim!=2 or q.shape[1]!=3 or a.shape!=q.shape or b.ndim!=3 or b.shape[1:]!=q.shape or not 1<=len(b)<=256 or not 1<=len(q)<=64:raise ValueError('bounded triadic star')
    qk,q=_validate(q);ak,a=_validate(a);bk,b=_validate(b)
    w=np.ones(len(q))if weights is None else np.asarray(weights,dtype=np.float64)
    if w.shape!=(len(q),)or not np.isfinite(w).all()or(w<=0).any()or(w>1e6).any():raise ValueError('positive fixed star weights')
    av=1+np.sum(a*a,axis=-1)[:,None]-2*a
    bv=1+np.sum(b*b,axis=-1)[...,None]-2*b
    # Known query: ordinary exact per-candidate difference bounds.
    qmax=1+np.sum(q*q,axis=-1)-2*q.min(-1)
    da=np.sum((a-q)**2,axis=-1);db=np.sum((b-q)**2,axis=-1)
    known=np.where(ak,da,qmax)[None,:]-np.where(bk,db,0.)
    # Unknown query: cancel its quadratic term using common vertices.
    both=np.max(av[None,:,:]-bv,axis=-1)
    unknown=np.where(ak[None,:]&bk,both,np.where(ak[None,:],av.max(-1)[None,:],np.where(bk,2-bv.min(-1),2.)))
    out=np.sum(np.where(qk[None,:],known,unknown)*w,axis=-1)+1e-8*np.sum(w)
    if self_index is not None:
        if type(self_index)is not int or not 0<=self_index<len(b)or not np.array_equal(a,b[self_index],equal_nan=False):
            # a and b already have missing cells mapped to zero; separately
            # require original masks to agree.
            raise ValueError('exact same candidate required for self')
        if not np.array_equal(ak,bk[self_index]):raise ValueError('same missing mask required')
        out[self_index]=0.
    return out
