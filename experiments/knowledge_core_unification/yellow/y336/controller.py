"""Fixed scalar feedback, only from already observed refractory-open comparator cells."""
import numpy as np
def next_gap(v,theta,refr):
    v=np.asarray(v,dtype=np.float32);theta=np.asarray(theta,dtype=np.float32);r=np.asarray(refr,dtype=np.float32)
    if v.shape!=(128,) or theta.shape!=v.shape or r.shape!=v.shape or not np.isfinite(v).all() or not np.isfinite(theta).all() or not np.isfinite(r).all():raise ValueError('actual comparator lanes')
    delta=(v-theta)[r<=0].astype(float)
    return float(np.quantile(delta,.9,method='linear')) if len(delta) else 0.
def increment(previous,enabled):
    a=np.asarray(previous,dtype=float)
    if a.shape!=(2,) or not np.isfinite(a).all() or type(enabled) is not bool:raise ValueError('prior feedback')
    return np.clip(.25*a,-.25,.25).tolist() if enabled else [0.,0.]
