"""Fixed DC preserving linear memory; no signal-fitted readout."""
import numpy as np
from legendre_context import impulse_response

def steady(a,b):
    v=np.linalg.solve(np.eye(len(b))-a,b)
    if not np.isfinite(v).all():raise ValueError('finite steady response')
    return v

def dc_decoder(a,b,window,lag,ridge=1e-8):
    r=impulse_response(a,b,4*window)
    y=np.zeros(len(r));y[lag]=1
    gram=r.T@r+ridge*np.eye(len(b));v=steady(a,b)
    w=np.linalg.solve(gram,r.T@y);q=np.linalg.solve(gram,v)
    w+=(1-w@v)/(v@q)*q
    if not np.isclose(w@v,1,rtol=0,atol=1e-10):raise ValueError('DC constraint failed')
    return w

def batch_steady(x,a,b):
    s=steady(a,b)[:,None]*x[0][None,:];out=[]
    for v in x:s=a@s+b[:,None]*v[None,:];out.append(s.copy())
    return np.stack(out)
