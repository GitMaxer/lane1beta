"""Offline empirical two-radius response calibration: NOT native derivatives.

Train-only shared linear correction of measured same-anchor finite secants.
Reject unstable directions and expose unidentifiable orthogonal components.
No live run, slot update, release or adaptive selection from validation.
"""
from __future__ import annotations

import math
import numpy as np


def calibrate_response_secants(directions, plus_h, minus_h, plus_half, minus_half,
                               base, surrogate_train, step_sizes, metric_scales,
                               train_families, *, validation_directions,
                               surrogate_validation, native_validation_secants,
                               validation_families, anchor_sha256, protocol_sha256,
                               odd_tolerance=.1, even_tolerance=.1, rank_rtol=1e-10,
                               blind_tolerance=.01, same_anchor_declared=False):
    """Estimate a correction only in span of stable, declared training directions.

    Native response arrays [family,direction,metric]. Steps h and h/2 use
    exactly identical anchor/protocol and unit slot directions. Base [family,
    metric] is the corresponding zero-intervention measurement. Validation
    contains independently measured secants; it cannot change the fit.
    """
    if same_anchor_declared is not True:
        raise ValueError("same exact anchor, protocol and independently measured responses required")
    for sha in (anchor_sha256,protocol_sha256):
        if not isinstance(sha,str) or len(sha)!=64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("explicit anchor and protocol hashes required")
    def families(ids):
        out=list(ids)
        if not 1<=len(out)<=1024 or any(not isinstance(x,str) or not x for x in out) or len(out)!=len(set(out)):
            raise ValueError("unique bounded family identities required")
        return out
    tf,vf=families(train_families),families(validation_families)
    if set(tf)&set(vf):raise ValueError("family overlap")
    V=np.asarray(directions,dtype=np.float64)
    Z=np.asarray(validation_directions,dtype=np.float64)
    if (V.ndim!=2 or Z.ndim!=2 or V.shape[1]!=Z.shape[1] or
            not 1<=len(V)<=128 or not 1<=len(Z)<=128 or not 1<=V.shape[1]<=1024 or
            not np.isfinite(V).all() or not np.isfinite(Z).all() or
            not np.allclose(np.linalg.norm(V,axis=1),1.,rtol=0.,atol=1e-8) or
            not np.allclose(np.linalg.norm(Z,axis=1),1.,rtol=0.,atol=1e-8)):
        raise ValueError("bounded finite unit directions required")
    h=np.asarray(step_sizes,dtype=np.float64);sc=np.asarray(metric_scales,dtype=np.float64)
    if (h.shape!=(len(V),) or sc.ndim!=1 or not 1<=len(sc)<=128 or
            not np.isfinite(h).all() or not np.isfinite(sc).all() or
            np.any(h<1e-8) or np.any(h>1.) or np.any(sc<1e-8) or np.any(sc>1e8) or
            any(type(x) not in (int,float) or not math.isfinite(x) or x<=0
                for x in (odd_tolerance,even_tolerance,rank_rtol,blind_tolerance)) or
            not 1e-14<=rank_rtol<=1e-3 or blind_tolerance>1.):
        raise ValueError("invalid bounded finite-response controls")
    def data(x,shape):
        a=np.asarray(x,dtype=np.float64)
        if a.shape!=shape or a.size>2_000_000 or not np.isfinite(a).all() or np.any(np.abs(a)>1e8):
            raise ValueError("invalid complete bounded response grid")
        return a
    sh=(len(tf),len(V),len(sc));vs=(len(vf),len(Z),len(sc))
    p,n,p2,n2=[data(x,sh) for x in (plus_h,minus_h,plus_half,minus_half)]
    b=data(base,(len(tf),len(sc)))[:,None,:]
    S=data(surrogate_train,sh);Sv=data(surrogate_validation,vs);Nv=data(native_validation_secants,vs)
    step=h[None,:,None]
    odd_h=(p-n)/(2*step);odd_half=(p2-n2)/step
    # Even displacement per radius: empirical nonlinearity/threshold proxy.
    even_h=(p+n-2*b)/(2*step);even_half=(p2+n2-2*b)/step
    odd_error=(np.abs(odd_half-odd_h)/sc).max(axis=(0,2))
    even_error=(np.maximum(np.abs(even_h),np.abs(even_half))/sc).max(axis=(0,2))
    stable=(odd_error<=odd_tolerance)&(even_error<=even_tolerance)
    C=np.zeros((V.shape[1],len(sc)));basis=np.empty((V.shape[1],0));s=np.empty(0)
    if stable.any():
        U,s,Vh=np.linalg.svd(V[stable],full_matrices=False)
        keep=s>s[0]*rank_rtol
        basis=Vh[keep].T
        residual=(odd_half[:,stable,:]-S[:,stable,:]).mean(axis=0)
        if keep.any():C=basis@((U[:,keep].T@residual)/s[keep,None])
    blind=np.linalg.norm(Z-(Z@basis)@basis.T,axis=1)
    correction=Z@C
    corrected=Sv+correction[None,:,:]
    covered=blind<=blind_tolerance
    def rmse(residual):
        if not covered.any():return None
        return float(np.sqrt(np.mean((residual[:,covered,:]/sc)**2)))
    return dict(status="EMPIRICAL_FINITE_SECANT_CALIBRATION_ONLY",
                anchor_sha256=anchor_sha256,protocol_sha256=protocol_sha256,
                train_family_count=len(tf),validation_family_count=len(vf),
                stable_directions=int(stable.sum()),total_train_directions=len(V),
                accepted_train_directions=stable.tolist(),odd_disagreement=odd_error.tolist(),
                even_displacement=even_error.tolist(),singular_values=s.tolist(),
                identified_span_rank=basis.shape[1],correction_matrix=C.tolist(),
                validation_blind_fraction=blind.tolist(),validation_in_span=covered.tolist(),
                validation_baseline_rmse_in_span=rmse(Nv-Sv),
                validation_corrected_rmse_in_span=rmse(Nv-corrected),
                validation_directions_in_span=int(covered.sum()),total_validation_directions=len(Z),
                derivative_claimed=False,exchangeability_verified=False,
                native_transfer_claimed=False,release_permitted=False)
