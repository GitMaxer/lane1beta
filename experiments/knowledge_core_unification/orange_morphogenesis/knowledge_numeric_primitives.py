"""Small exact numerical primitives shared by the detached HDC core.
No data loaders, benchmark dependencies, neural runtime or I/O.
Canonical array digest and immutable float64 payload retain prior bytes.
"""
from hashlib import sha256
import numpy as np
def digest_array(x):
    a=np.ascontiguousarray(x)
    return sha256(str(a.dtype).encode()+b'\0'+str(a.shape).encode()+b'\0'+a.tobytes()).hexdigest()
def frozen(z):
    a=np.asarray(z,dtype=np.float64,order='C')
    return np.frombuffer(a.tobytes(),dtype=np.float64).reshape(a.shape)
