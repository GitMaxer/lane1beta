"""Deep Research V I: float64 argmax candidate frontier, never a decoder."""
from __future__ import annotations
import numpy as np
from .memory import array,digest


def candidate_frontier(W,query,*,bits=8,check_oracle=True):
    """Reference quantization + residual interval + exact candidate rescoring.

    Mathematical bounds are valid in real arithmetic. Float64 numerical
    slack is conservative for this reference but not a hardware certificate.
    Native FP32/16, sampling, EOS adjustments, full scores and training remain
    on the original path. No inference shortcut is installed.
    """
    w,h=array(W,2,'W'),array(query,1,'query')
    if not len(w) or not len(h) or w.shape[1]!=len(h) or type(bits) is not int or not 2<=bits<=8 or type(check_oracle) is not bool:
        raise ValueError('invalid frontier geometry')
    levels=2**(bits-1)-1
    scale=np.max(np.abs(w),axis=1)/levels
    safe=np.where(scale>0,scale,1.)
    approx_w=np.rint(w/safe[:,None])*safe[:,None]
    approx=approx_w@h
    radius=np.linalg.norm(w-approx_w,axis=1)*np.linalg.norm(h)
    # Derive a generous scale-dependent margin for the real-arithmetic
    # residual bound plus reference dot-product rounding, not a CUDA claim.
    magnitude=(np.abs(w)+np.abs(approx_w))@np.abs(h)
    eps=np.finfo(float).eps
    slack=(32*(len(h)+1)*eps)*(magnitude+radius)+np.finfo(float).tiny
    radius=np.nextafter(radius+slack,np.inf)
    lower=approx-radius; upper=approx+radius
    if not np.isfinite(lower).all() or not np.isfinite(upper).all(): raise ValueError('nonfinite frontier')
    candidates=np.flatnonzero(upper>=np.max(lower))
    scores=w[candidates]@h
    # np.flatnonzero returns ascending order; np.argmax first-match tie rule.
    winner=int(candidates[np.argmax(scores)])
    oracle=int(np.argmax(w@h)) if check_oracle else None
    return {'candidate_count':len(candidates),'candidates':candidates,'winner_index':winner,
            'oracle_index':oracle,'oracle_match':None if oracle is None else winner==oracle,
            'approximate_winner':int(np.argmax(approx)),'weight_sha256':digest(w),
            'bits':bits,'execution_permitted':False}
