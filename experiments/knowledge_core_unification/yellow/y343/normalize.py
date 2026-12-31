"""Fixed known-span bounded read gain; no teacher or identity input."""
import numpy as np
def normalize(x,M,Q):
    x=np.asarray(x,dtype=float);M=np.asarray(M,dtype=float);Q=np.asarray(Q,dtype=float)
    if M.ndim!=2 or x.shape!=(M.shape[0],) or Q.ndim!=2 or Q.shape[0]!=M.shape[0] or not all(np.isfinite(v).all() for v in (x,M,Q)) or abs(float(np.linalg.norm(x))-1)>1e-10:raise ValueError('geometry')
    rho=float(np.linalg.norm(Q.T@x))
    if rho<.25:return None,rho
    return (x@M)/max(.5,rho),rho
