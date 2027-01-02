"""G50 exact dependency-preserving pairwise simplex distance bounds.

All candidates share the same unknown query facet. Independent per-distance
intervals lose this common variable. For two observed candidates a,b, the
squared difference cancels ||q||² and is affine in q. Its extrema are at
the three simplex vertices. If one candidate is unknown, the extrema are
obtained by either matching the query or taking a simplex vertex. No
completion estimate, learned assumption, or semantic authority is issued.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PairwiseRefinement:
    possible:tuple[int,...]
    eliminations:tuple[tuple[int,int,float],...]
    comparisons:int
    status:str


def difference_upper(query, candidates, *, weights=None):
    """Upper bound matrix U[i,j] >= d(query, i) - d(query, j).
    Lower matrix is -U.T. Each missing coordinate is an independent
    simplex except the one shared query coordinate. Maximum 64 candidates.
    """
    from .observed_facet_bounds import facet_bounds
    q=np.asarray(query,dtype=np.float64); x=np.asarray(candidates,dtype=np.float64)
    if not 1<=len(x)<=64:raise ValueError('bounded pairwise candidate count')
    facet_bounds(q,x,weights=weights) # validate exact shape/simplex/weights
    w=np.ones(len(q))if weights is None else np.asarray(weights,dtype=np.float64)
    U=np.zeros((len(x),len(x)),dtype=np.float64)
    for k in range(len(q)):
        z=x[:,k,:];known=np.isfinite(z).all(-1);z=np.where(known[:,None],z,0.)
        # Matrix of squared distances from known z to each simplex vertex.
        vertex=1+np.sum(z*z,axis=-1)[:,None]-2*z
        vmax=vertex.max(-1);vmin=vertex.min(-1)
        if np.isfinite(q[k]).all():
            d=np.sum((z-q[k])**2,axis=-1)
            M=1+np.sum(q[k]**2)-2*np.min(q[k])
            lo=np.where(known,d,0.);hi=np.where(known,d,M)
            u=hi[:,None]-lo[None,:]
        else:
            # T[i,j] is max over query vertex of the common-query
            # difference of two known candidate distances.
            T=np.max(vertex[:,None,:]-vertex[None,:,:],axis=-1)
            u=np.where(known[:,None]&known[None,:],T,
                       np.where(known[:,None],vmax[:,None],
                                np.where(known[None,:],2-vmin[None,:],2.)))
        U+=w[k]*u
    U+=1e-8*np.sum(w)
    np.fill_diagonal(U,0.) # the same candidate variable, not independent
    return U


def refine_possible(query, candidates, possible, *, weights=None, max_candidates=64):
    """Only refine the caller's G49 possible set, never enlarge it.
    If too large or no query uncertainty, keep the incumbent as-is.
    """
    q=np.asarray(query,dtype=np.float64);x=np.asarray(candidates,dtype=np.float64)
    if type(possible)is not tuple or not possible or len(set(possible))!=len(possible) or any(type(i)is not int or not 0<=i<len(x)for i in possible):
        raise ValueError('explicit unique possible candidate indices')
    if type(max_candidates)is not int or not 2<=max_candidates<=64:raise ValueError('bounded pairwise cap')
    if len(possible)==1 or np.isfinite(q).all():return PairwiseRefinement(possible,(),0,'not_needed')
    if len(possible)>max_candidates:return PairwiseRefinement(possible,(),0,'scope_exceeds_cap')
    upper=difference_upper(q,x[list(possible)],weights=weights)
    excluded=[];keep=[]
    for j,k in enumerate(possible):
        witness=int(np.argmin(upper[:,j]))
        if upper[witness,j]<0:
            excluded.append((k,possible[witness],float(upper[witness,j])))
        else:keep.append(k)
    # Strict global dominance is acyclic mathematically. An empty set
    # indicates a numerical/data defect, never choose an arbitrary winner.
    if not keep:return PairwiseRefinement(possible,(),len(possible)*(len(possible)-1),'inconsistent_bounds')
    return PairwiseRefinement(tuple(keep),tuple(excluded),len(possible)*(len(possible)-1),'qualified_geometry')
