"""M53 source-calibrated residual transport.
Conditional prediction p=m+r; choose a bounded gain on the residual from
separate actual sensor TRAIN pairs, not from held observations or labels.
This is a numerical research helper, not a provenance-qualified owner.
"""
import numpy as np

def gain(mean,conditional,target,*,ridge=0.,prior=0.):
    m,p,y=(np.asarray(v,float) for v in (mean,conditional,target))
    if m.ndim!=2 or m.shape!=p.shape or p.shape!=y.shape or not len(m) or not np.isfinite(np.stack([m,p,y])).all() or not 0<=prior<=1 or not np.isfinite(ridge) or ridge<0:raise ValueError('finite independent calibration rows')
    # Relative squared error weighting from TRAIN observed physical magnitude;
    # scalar closed-form constrained least squares, no class/output targets.
    w=1./np.maximum(np.sum(y*y,axis=1),1e-12);r=p-m
    den=float(np.sum(w*np.sum(r*r,axis=1)))+ridge
    if den<=1e-12:return float(prior)
    return float(np.clip((np.sum(w*np.sum(r*(y-m),axis=1))+ridge*prior)/den,0.,1.))
def blend(mean,conditional,weight):
    m,p=np.asarray(mean,float),np.asarray(conditional,float)
    if m.shape!=p.shape or not np.isfinite(m).all() or not np.isfinite(p).all() or not np.isfinite(weight) or not 0<=weight<=1:raise ValueError('bounded residual intervention')
    return m+weight*(p-m)
