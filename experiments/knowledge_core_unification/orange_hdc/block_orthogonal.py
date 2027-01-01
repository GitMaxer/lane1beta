"""Block-local orthogonal Hadamard sign preconditioner; exact mathematical adjoint."""
import numpy as np
BLOCKS=((0,64),(64,128),(128,384),(384,512),(512,516))
def fwht(x):
    y=np.ascontiguousarray(x,dtype=np.float64).copy();n=y.shape[-1]
    if n<1 or n&(n-1):raise ValueError('power-of-two block')
    h=1
    while h<n:
        z=y.reshape(*y.shape[:-1],-1,2,h);a=z[...,0,:].copy();b=z[...,1,:].copy()
        z[...,0,:]=a+b;z[...,1,:]=a-b;h*=2
    return y/np.sqrt(n)
class BlockOrthogonal:
    def __init__(self,seed):
        self.sign=np.random.default_rng(seed).choice(np.array([-1.,1.]),516)
    def forward(self,x):
        x=np.asarray(x,dtype=np.float64)
        if x.shape[-1]!=516:raise ValueError('exact physical block geometry')
        return np.concatenate([fwht(x[...,a:b]*self.sign[a:b])for a,b in BLOCKS],axis=-1)
    def inverse(self,x):
        x=np.asarray(x,dtype=np.float64)
        if x.shape[-1]!=516:raise ValueError('exact physical block geometry')
        return np.concatenate([fwht(x[...,a:b])*self.sign[a:b]for a,b in BLOCKS],axis=-1)
    def involution(self,x,mask):
        return self.inverse(self.forward(x)*mask)
def effective(x):
    x=np.asarray(x,dtype=np.float64);p=x*x/np.sum(x*x,axis=-1,keepdims=True)
    return 1/np.sum(p*p,axis=-1)
