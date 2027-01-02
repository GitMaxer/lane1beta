"""Grouped ridge FIT-CV with deleted group sufficient statistics.

Repeated rows in one group each receive 1/n_g of its vote. All fold
statistics recomputed from per-group sums relative to the full FIT
group-balanced origin; no outer CAL/HELD data enter. Keep lambda=0
on original weighted design lstsq path. Positive-lambda CV candidates
may use batched solves or one eigendecomposition/fold. Strict final
map uses reference fitter. Ill-conditioning, cancellation, near scores,
workspace limits fall back to reference. Approximate CV scores are
diagnostics (not exact receipt values); final selected map is tested
bitwise. No current-source authority or runtime permission.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from hashlib import sha256
import json
import numpy as np

from .benchmark_wisdm_interspace import fit_ridge,grouped_select,weights
from .ridge_selection import CHOICES,select_batched

@dataclass(frozen=True)
class GroupedRidgeSelection:
    matrix:np.ndarray
    origin:np.ndarray
    fraction:float
    scores:tuple[float,...]
    fit_group_count:int
    stats_groups:int
    positive_solves:int
    eigen_fits:int
    zero_fits:int
    reference_group_cv_fits:int
    logical_workspace_bytes:int
    fallback_reason:str|None
    execution_permitted:bool=field(default=False,init=False)

    def __post_init__(self):
        for field_name in ("matrix","origin"):
            a=np.asarray(getattr(self,field_name),dtype="<f8")
            object.__setattr__(self,field_name,np.frombuffer(a.tobytes(),dtype="<f8").reshape(a.shape))

    @property
    def map_digest(self):
        h=sha256(json.dumps((self.matrix.shape,self.origin.shape,self.fraction),
                            separators=(",",":")).encode())
        for a in (self.matrix,self.origin):
            h.update(np.asarray(a,dtype="<f8").tobytes())
        return h.hexdigest()

def strict_group_scores(X,Y,g):
    """Reference group-held scores, equal participant votes."""
    loss=[]
    for f in CHOICES:
        e=[]
        for u in np.unique(g):
            keep=g!=u;M,t=fit_ridge(X[keep],Y[keep],g[keep],f)
            pred=X[~keep]@M+t
            e.append(float(np.mean((pred-Y[~keep])**2)))
        loss.append(float(np.mean(e)))
    return tuple(loss)

def _selection(M,t,f,s,n,**kw):
    return GroupedRidgeSelection(M,t,float(f),tuple(map(float,s)),n,**kw)

def select_grouped_fast(X,Y,groups,*,solver="spectral",max_workspace_bytes=16<<20):
    """Optimize private FIT-CV only; never a source validation shortcut."""
    X,Y,g=np.asarray(X,dtype=np.float64),np.asarray(Y,dtype=np.float64),np.asarray(groups)
    if (X.ndim!=2 or Y.ndim!=2 or len(X)!=len(Y) or g.shape!=(len(X),)
        or not 1<=X.shape[1]<=128 or not 1<=Y.shape[1]<=128 or not 3<=len(X)<=4096
        or not np.isfinite(X).all() or not np.isfinite(Y).all()
        or solver not in ("spectral","solve") or type(max_workspace_bytes)is not int
        or max_workspace_bytes<0):
        raise ValueError("bounded finite grouped FIT data and workspace")
    unique,idx,count=np.unique(g,return_inverse=True,return_counts=True)
    n=len(unique);d=X.shape[1];q=Y.shape[1];k=len(CHOICES)-1
    if n<3:raise ValueError("at least three independent FIT groups")
    stats_count=solve_count=eigen_count=zero_count=actual_workspace=0
    def fallback(reason):
        # Original optimized one-row control remains exact. Multirow strict
        # scores use the same group iteration and weighted fitter.
        if n==len(g):
            r=select_batched(X,Y,max_workspace_bytes=max_workspace_bytes)
            return _selection(r.matrix[:-1],r.matrix[-1],r.fraction,r.scores,n,
                              stats_groups=0,positive_solves=0,eigen_fits=0,zero_fits=0,
                              reference_group_cv_fits=0,logical_workspace_bytes=r.logical_workspace_bytes,
                              fallback_reason=reason)
        scores=strict_group_scores(X,Y,g)
        f=CHOICES[int(np.argmin(scores))];M,t=fit_ridge(X,Y,g,f)
        return _selection(M,t,f,scores,n,stats_groups=stats_count,positive_solves=solve_count,eigen_fits=eigen_count,
                          zero_fits=zero_count,reference_group_cv_fits=n*len(CHOICES),
                          logical_workspace_bytes=actual_workspace,fallback_reason=reason)
    if n==len(g):return fallback("single_row_reference")
    # Conservative logical allocation count, not process RSS. Keep one
    # positive lambda at a time (solve) or batched eigensystem (spectral).
    workspace=8*(4*len(g)*(d+q)+n*(5*d*d+4*d*q+4*d+4*q)+
                 k*len(g)*q+4*d*d+4*d*q)
    if workspace>max_workspace_bytes or n>128:return fallback("workspace")
    try:
        actual_workspace=workspace
        # Fixed origin only for numerical centering, not a fold training
        # statistic. Fold-centered mean subtraction below removes the
        # deleted group's contribution algebraically.
        w=weights(g);x0=w@X;y0=w@Y
        A=X-x0;B=Y-y0
        # Guard subtraction precision for data with huge common offsets.
        if (np.max(abs(X))>1.e7*max(1.,np.max(abs(A))) or
            np.max(abs(Y))>1.e7*max(1.,np.max(abs(B)))):
            return fallback("offset_condition")
        parts=[];means_x=[];means_y=[];grams=[];cross=[]
        for i in range(n):
            pos=np.flatnonzero(idx==i);parts.append(pos)
            a,b=A[pos],B[pos];ni=len(pos)
            means_x.append(a.mean(0));means_y.append(b.mean(0))
            grams.append((a.T@a)/ni);cross.append((a.T@b)/ni);stats_count+=1
        mx,my,G,C=map(np.asarray,(means_x,means_y,grams,cross))
        xm=(mx.sum(0)-mx)/(n-1);ym=(my.sum(0)-my)/(n-1)
        raw_g=(G.sum(0)-G)/(n-1)
        raw_c=(C.sum(0)-C)/(n-1)
        gram=raw_g-xm[:,:,None]*xm[:,None,:]
        cov=raw_c-xm[:,:,None]*ym[:,None,:]
        # Covariance cancellation after deleting a dominant group must not
        # fabricate an informative positive-lambda fit.
        trace=np.trace(gram,axis1=1,axis2=2);scale=trace/d
        cancellation=np.max(np.trace(G,axis1=1,axis2=2))/max(1e-300,float(np.min(trace)))
        if np.any(scale<1e-14) or not np.isfinite(cancellation) or cancellation>1.e6:
            return fallback("deleted_group_condition")
        if not np.isfinite(gram).all() or not np.isfinite(cov).all():return fallback("nonfinite")
        # Score zero lambda with original design and cutoff, not Gram inverse.
        zero=[]
        for i,pos in enumerate(parts):
            keep=idx!=i;M,t=fit_ridge(X[keep],Y[keep],g[keep],0.)
            zero.append(float(np.mean((X[pos]@M+t-Y[pos])**2)));zero_count+=1
        positive=[];ident=np.eye(d)
        if solver=="spectral":
            ev,U=np.linalg.eigh(gram);eigen_count+=n
            if np.any(ev[:,0]<-1e-10*np.maximum(trace,1.)):
                return fallback("gram_condition")
            # Negative tiny roundoff eigenvalues are retained when the
            # positive ridge shift dominates; otherwise strict path.
            rhs=U.transpose(0,2,1)@cov
        for f in CHOICES[1:]:
            shift=f*scale
            if solver=="spectral":
                den=ev+shift[:,None]
                if np.any(den<=0) or not np.isfinite(den).all():return fallback("ridge_condition")
                W=U@(rhs/den[:,:,None])
            else:
                W=np.linalg.solve(gram+shift[:,None,None]*ident,cov);solve_count+=n
            bias=(ym+y0)-np.einsum("ni,niq->nq",xm+x0,W)
            e=[]
            for i,pos in enumerate(parts):
                e.append(float(np.mean((X[pos]@W[i]+bias[i]-Y[pos])**2)))
            positive.append(float(np.mean(e)))
        scores=np.r_[np.mean(zero),positive]
        if not np.isfinite(scores).all():return fallback("nonfinite_score")
        # Conservative empirical score-gap guard reflecting deletion and
        # smallest ridge shift. This is not a formal interval certificate:
        # exact output parity is explicitly tested on real and adversarial
        # panels; retain the strict path for ambiguous cases.
        ranked=np.sort(scores);guard=max(1.,float(ranked[-1]))*max(
            1e-10,4096*np.finfo(float).eps*d/.001*max(1.,cancellation))
        if ranked[1]-ranked[0]<=guard:return fallback("score_gap")
        f=CHOICES[int(np.argmin(scores))]
        # Exact final original map, same grouped weights/FIT rows.
        M,t=fit_ridge(X,Y,g,f)
        return _selection(M,t,f,scores,n,stats_groups=stats_count,
                          positive_solves=solve_count,eigen_fits=eigen_count,zero_fits=zero_count,
                          reference_group_cv_fits=0,logical_workspace_bytes=actual_workspace,fallback_reason=None)
    except np.linalg.LinAlgError:
        return fallback("linear_algebra")
