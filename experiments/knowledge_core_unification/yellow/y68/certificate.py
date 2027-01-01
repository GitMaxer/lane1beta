"""Conservative full-vocabulary omitted rival certificate without dense baseline.
A fail-closed component: unverified rows require exact full-score fallback.
"""
import numpy as np
def bounds(W,X,known):
    W=np.asarray(W,np.float64);X=np.asarray(X,np.float64)
    assert W.ndim==2 and X.ndim==2 and W.shape[0]==X.shape[1] and np.isfinite(W).all()and np.isfinite(X).all()
    known=np.array(sorted(set(known)));outside=np.setdiff1d(np.arange(W.shape[1]),known,assume_unique=True);assert 0<len(outside)
    # Positive Cauchy-Schrödinger bound, conservatively rounded upwards
    # for bounded FP64 dot via explicit component-square sums.
    O=W[:,outside];xn=np.sqrt(np.sum(X*X,axis=1));wn=np.sqrt(np.sum(O*O,axis=0))
    upper=xn*wn.max()
    # Optional tighter per-column block bound: still no x·w score values.
    if W.shape[0]==516:
        xb=np.stack([np.sqrt(np.sum(X[:,a:b]*X[:,a:b],axis=1))for a,b in ((0,384),(384,512),(512,516))],axis=1)
        wb=np.stack([np.sqrt(np.sum(O[a:b]*O[a:b],axis=0))for a,b in ((0,384),(384,512),(512,516))],axis=0)
        upper=np.minimum(upper,(xb@wb).max(axis=1))
    # Bound floating addition/multiplication and norm sums; deliberately
    # loose for this bounded actual/native data, no arbitrary magnitude claim.
    slack=4096*np.finfo(np.float64).eps*np.maximum(1.,np.abs(upper))
    return np.nextafter(upper+slack,np.inf),outside
def update_bound(a,e):
    # a[n,2] includes gain. e[2,V_omitted] actual full gradient error.
    assert a.ndim==2 and a.shape[1]==2 and e.shape[0]==2
    lo=e.min(axis=1);hi=e.max(axis=1)
    z=np.where(a>=0,a*hi,a*lo).sum(axis=1)
    eps=64*np.finfo(np.float64).eps*np.maximum(1.,np.sum(np.abs(a)*np.maximum(abs(lo),abs(hi)),axis=1))
    return np.nextafter(z+eps,np.inf)
def certified(known_scores,y_known,upper):
    a=known_scores.copy();a[np.arange(len(y_known)),y_known]=-np.inf
    rival=a.max(axis=1);eps=64*np.finfo(np.float64).eps*np.maximum(1.,np.abs(rival)+np.abs(upper))
    return rival>upper+eps

def stream_bounds(W,X,known,chunk=2048):
    """Stream actual FP32 projector columns; no whole FP64 matrix or
    N×V output score allocation. Same conservative bound."""
    W=np.asarray(W);X=np.asarray(X,np.float64)
    assert W.ndim==2 and X.ndim==2 and W.shape[0]==X.shape[1] and type(chunk)is int and 0<chunk<=4096 and np.isfinite(X).all()
    O=np.setdiff1d(np.arange(W.shape[1]),np.array(sorted(set(known))),assume_unique=True);assert len(O)>0
    xn=np.sqrt(np.sum(X*X,axis=1));wm=0.;peak=0
    blockwise=W.shape[0]==516
    if blockwise:
        blocks=((0,384),(384,512),(512,516))
        xb=np.stack([np.sqrt(np.sum(X[:,a:b]*X[:,a:b],axis=1))for a,b in blocks],axis=1);bu=np.full(len(X),-np.inf)
    for start in range(0,len(O),chunk):
        Q=W[:,O[start:start+chunk]].astype(np.float64);assert np.isfinite(Q).all()
        peak=max(peak,Q.nbytes);wm=max(wm,float(np.sqrt(np.sum(Q*Q,axis=0)).max()))
        if blockwise:
            wb=np.stack([np.sqrt(np.sum(Q[a:b]*Q[a:b],axis=0))for a,b in blocks],axis=0)
            bu=np.maximum(bu,(xb@wb).max(axis=1))
    upper=xn*wm
    if blockwise:upper=np.minimum(upper,bu)
    slack=4096*np.finfo(np.float64).eps*np.maximum(1.,np.abs(upper))
    return np.nextafter(upper+slack,np.inf),O,peak
