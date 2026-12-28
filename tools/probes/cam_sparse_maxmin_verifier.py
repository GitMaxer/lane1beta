"""Detached full-rival numeric witness check for CAM XCIV.

No solver, source capture, native owner, decoder, or write. Ordered columns are
explicit caller observations; no token/physical provenance is inferred.
For any nonnegative normalized sparse dual weights over (row,target,rival),
G=sum(lambda*x*(e_target-e_rival)^T). For any chosen terminal multiplier B,
< G,D > = < G-T.T@B,D > + < B,T@D >. Thus for Frobenius radius R and
entrywise terminal drift <= eps an upper bound is
lambda@g + R*||G-T.T@B||_F + eps*||B||_1.
No full constraint Gram, rank truncation, or exact-nullspace assertion.
Numerical checking uses float64 arithmetic and conservative scale-dependent
outward padding, not certified interval arithmetic or native FP32 parity.
"""
from __future__ import annotations
import math
import numpy as np

_MAX_MATRIX_BYTES=128 << 20
_MAX_WIDTH=1024
_MAX_VOCAB=50257
_MAX_ROWS=64
_MAX_DUAL=256
_MAX_BLOCK=512
_PAD=1e-8


def _scalar(v,name,lo,hi):
    if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:
        raise ValueError(f"invalid {name}")
    return float(v)


def _array(a,dtype,shape,name):
    if type(a) is not np.ndarray or a.dtype!=dtype or a.shape!=shape:
        raise ValueError(f"invalid {name} geometry")


def _pad(scale):
    return _PAD*np.maximum(1.,scale)


def _validate(W,X,Y,T,block):
    if (type(W) is not np.ndarray or W.ndim!=2 or W.dtype!=np.float32 or
            not 1<=W.shape[0]<=_MAX_WIDTH or not 2<=W.shape[1]<=_MAX_VOCAB
            or W.nbytes>_MAX_MATRIX_BYTES):
        raise ValueError("invalid bounded projector")
    d,v=W.shape
    if type(X) is not np.ndarray or X.ndim!=2 or not 1<=len(X)<=_MAX_ROWS:
        raise ValueError("invalid fit rows")
    if type(T) is not np.ndarray or T.ndim!=2 or not 1<=len(T)<=_MAX_ROWS:
        raise ValueError("invalid terminal rows")
    _array(X,np.float32,(len(X),d),"fit")
    _array(T,np.float32,(len(T),d),"terminal")
    _array(Y,np.int64,(len(X),),"target")
    if (not np.isfinite(X).all() or not np.isfinite(T).all() or
            np.any(Y<0) or np.any(Y>=v) or
            type(block) is not int or not 1<=block<=_MAX_BLOCK):
        raise ValueError("invalid fit, target or block")


def _scan(W,X,Y,T,candidate,block):
    """Scan every rival, bounding candidate norm and terminal drift in blocks."""
    x=X.astype(np.float64); t=T.astype(np.float64)
    w=W if candidate is None else candidate
    target=w[:,Y].T.astype(np.float64)
    scores=(x*target).sum(axis=1)
    target_scale=(np.abs(x)*np.abs(target)).sum(axis=1)
    if not np.isfinite(target).all():
        raise ValueError("nonfinite target column")
    lows=np.full(len(x),np.inf); observed=np.full(len(x),np.inf)
    rivals=np.full(len(x),-1,dtype=np.int64)
    norm_parts=[]; drift=0.; drift_bound=0.
    for lo in range(0,W.shape[1],block):
        hi=min(W.shape[1],lo+block)
        base=W[:,lo:hi].astype(np.float64)
        c=base if candidate is None else candidate[:,lo:hi].astype(np.float64)
        if not np.isfinite(base).all() or not np.isfinite(c).all():
            raise ValueError("nonfinite projector column")
        z=x@c
        margin=scores[:,None]-z
        scale=target_scale[:,None]+np.abs(x)@np.abs(c)
        lower=margin-_pad(scale)
        inside=np.flatnonzero((Y>=lo)&(Y<hi))
        margin[inside,Y[inside]-lo]=np.inf
        lower[inside,Y[inside]-lo]=np.inf
        ix=np.argmin(margin,axis=1)
        vals=margin[np.arange(len(x)),ix]
        changed=vals<observed
        observed[changed]=vals[changed]
        rivals[changed]=lo+ix[changed]
        lows=np.minimum(lows,lower.min(axis=1))
        if candidate is not None:
            delta=c-base
            norm_parts.append(float(np.sum(delta*delta,dtype=np.float64)))
            actual=t@delta
            abs_sum=np.abs(t)@np.abs(delta)
            drift=max(drift,float(np.abs(actual).max()))
            drift_bound=max(drift_bound,float((np.abs(actual)+_pad(abs_sum)).max()))
    norm=math.sqrt(math.fsum(norm_parts)) if candidate is not None else 0.
    return dict(observed_min_margin=float(observed.min()),outward_lower=float(lows.min()),
                row_min_margins=observed.tolist(),row_outward_lowers=lows.tolist(),
                row_worst_rivals=rivals.tolist(),checked_rivals=len(x)*(W.shape[1]-1),
                rounded_delta_norm=norm,rounded_delta_norm_upper=norm+float(_pad(norm)),
                terminal_max_drift=drift,terminal_drift_upper=drift_bound)


def verify(W,X,Y,T,position,rival,weight,*,radius,margin,terminal_epsilon=0.,
           terminal_coefficients=None,candidate=None,block=256):
    """Validate supplied sparse simplex and optional actual rounded full W."""
    _validate(W,X,Y,T,block)
    radius=_scalar(radius,"radius",0.,1e8)
    margin=_scalar(margin,"margin",0.,1e8)
    eps=_scalar(terminal_epsilon,"terminal drift",0.,1e8)
    if type(position) is not np.ndarray or position.ndim!=1 or not 1<=len(position)<=_MAX_DUAL:
        raise ValueError("invalid sparse dual inventory")
    m=len(position)
    _array(position,np.int64,(m,),"dual positions")
    _array(rival,np.int64,(m,),"dual rivals")
    _array(weight,np.float64,(m,),"dual weights")
    if (np.any(position<0) or np.any(position>=len(X)) or
            np.any(rival<0) or np.any(rival>=W.shape[1]) or
            np.any(Y[position]==rival) or not np.isfinite(weight).all() or
            np.any(weight<0) or np.any(weight>1)):
        raise ValueError("invalid sparse simplex")
    total=math.fsum(weight.tolist())
    if not .9999999999<=total<=1.0000000001:
        raise ValueError("dual weights must sum to one")
    if len(set(zip(position.tolist(),rival.tolist())))!=m:
        raise ValueError("duplicate dual constraint")
    if candidate is not None:
        _array(candidate,np.float32,W.shape,"rounded candidate")
    cols=np.unique(np.concatenate((Y[position],rival)))
    ind={int(c):i for i,c in enumerate(cols)}
    # Sparse columns only, even when vocabulary contains all 50,257 rivals.
    d=W.shape[0]; g=np.zeros((d,len(cols)),dtype=np.float64)
    gabs=np.zeros_like(g)
    terms=[]; base_scale=[]
    for p,j,wi in zip(position,rival,weight,strict=True):
        a=int(Y[p]); x=X[p].astype(np.float64)
        wa=W[:,a].astype(np.float64); wb=W[:,j].astype(np.float64)
        if not np.isfinite(wa).all() or not np.isfinite(wb).all():
            raise ValueError("nonfinite dual column")
        gx=float(wi)*x
        g[:,ind[a]]+=gx; g[:,ind[int(j)]]-=gx
        gabs[:,ind[a]]+=np.abs(gx);gabs[:,ind[int(j)]]+=np.abs(gx)
        terms.append(float(wi)*float(x@(wa-wb)))
        base_scale.append(float(wi)*float(np.abs(x)@(np.abs(wa)+np.abs(wb))))
    if terminal_coefficients is None:
        parallel=np.zeros_like(g); parallel_scale=np.zeros_like(g); bnorm=0.
    else:
        _array(terminal_coefficients,np.float64,(len(T),len(cols)),"terminal coefficients")
        if not np.isfinite(terminal_coefficients).all() or np.max(np.abs(terminal_coefficients))>1e12:
            raise ValueError("invalid terminal multiplier")
        t=T.astype(np.float64); b=terminal_coefficients
        parallel=t.T@b
        parallel_scale=np.abs(t).T@np.abs(b)
        bnorm=float(np.abs(b).sum(dtype=np.float64))
    # For exact real normalization, use unnormalized dual coefficients then
    # divide by their total. The additional scale padding covers numeric
    # arithmetic and normalization conservatively in the bounded domain.
    residual=float(np.linalg.norm(g-parallel))
    unnormalized=math.fsum(terms)+radius*residual+eps*bnorm
    scale=math.fsum(base_scale)+radius*float(np.linalg.norm(gabs+parallel_scale))+eps*bnorm
    upper=unnormalized/total+float(_pad(scale/total))
    if not math.isfinite(upper):
        raise ValueError("nonfinite dual calculation")
    original=_scan(W,X,Y,T,None,block)
    checked=None
    if candidate is not None:
        checked=_scan(W,X,Y,T,candidate,block)
    feasible=checked is not None and (checked["rounded_delta_norm_upper"]<=radius and
                     checked["terminal_drift_upper"]<=eps and checked["outward_lower"]>=margin)
    infeasible=upper<margin
    if feasible and infeasible:
        raise RuntimeError("inconsistent numerical witnesses")
    status=("numerical_feasible_witness" if feasible else
            "conditional_numerical_infeasible" if infeasible else "unresolved")
    return dict(status=status,execution_permitted=False,numeric_not_interval=True,
                radius=radius,margin=margin,terminal_entrywise_epsilon=eps,
                full_vocabulary=W.shape[1],sparse_dual_constraints=m,
                sparse_dual_columns=cols.tolist(),dual_upper=upper,
                dual_raw_upper=unnormalized/total,numeric_pad=_PAD,
                original=original,candidate=checked)
