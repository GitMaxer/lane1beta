"""M112 verified same-source residual between 256 and 512 chart resolutions.

The higher resolution prediction must be independently admitted with the
same source registry, measured frame and 64D cue. Same source proof and
directed chart, no actual postcondition at query time. Residual sampled
on coarse-grid interval midpoints using physical units and normalized
by sqrt(number of samples); 246 coordinates plus fixed zero padding.
"""
import numpy as np
from .goal_context_owner import verify
from .goal_field_receipt import admit,resolve

def _detail(low,high):
    lo=np.asarray(low,float);hi=np.asarray(high,float)
    if lo.shape!=(256,) or hi.shape!=(512,) or not np.isfinite(lo).all() or not np.isfinite(hi).all():raise ValueError('qualified resolution fields')
    a=lo[:252].reshape(42,6)*np.sqrt(42);b=hi[:510].reshape(85,6)*np.sqrt(85)
    u=np.linspace(0,1,42);v=np.linspace(0,1,85);q=(u[1:]+u[:-1])*.5
    delta=np.stack([np.interp(q,v,b[:,j])-np.interp(q,u,a[:,j]) for j in range(6)],axis=1).ravel()/np.sqrt(len(q))
    return np.pad(delta,(0,256-len(delta)))

def qualify_detail(low_owner,high_owner,registry,low_receipt,raw,cue,*,expected_low,expected_high,expected_registry,expected_receipt):
    verify(low_owner,registry,expected_low,expected_registry);verify(high_owner,registry,expected_high,expected_registry)
    if low_owner.width!=256 or high_owner.width!=512:return None
    low=resolve(low_owner,registry,low_receipt,raw,cue,expected_owner=expected_low,expected_registry=expected_registry,expected_receipt=expected_receipt)
    if low is None:return None
    hr=admit(high_owner,registry,raw,cue,expected_owner=expected_high,expected_registry=expected_registry)
    if hr is None or hr.proof!=low_receipt.proof:return None
    high=resolve(high_owner,registry,hr,raw,cue,expected_owner=expected_high,expected_registry=expected_registry,expected_receipt=hr.digest())
    if high is None:return None
    inv=dict(registry.rows)
    def keys(o,p):return [(c.state,c.goal) for c in o.charts if set(inv[g] for g in c.groups)<=set(p)]
    l=keys(low_owner,low_receipt.proof);h=keys(high_owner,hr.proof)
    if len(l)!=1 or l!=h:return None
    return _detail(low,high)
