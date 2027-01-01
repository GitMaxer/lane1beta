"""Fixed-order detached Legendre temporal memory, explicit known samples only."""
import functools
import numpy as np
from scipy.linalg import expm
from numpy.polynomial.legendre import legvander

def matrices(order,window,dtype=np.float64):
    if type(order)is not int or type(window)is not int or not 1<=order<=64 or not 2<=window<=4096:
        raise ValueError('bounded integer order/window')
    i=np.arange(order)[:,None];j=np.arange(order)[None,:]
    a=(2*i+1)*np.where(i<j,-1,np.where((i-j+1)%2,-1,1))/window
    b=(2*i[:,0]+1)*np.where(i[:,0]%2,-1,1)/window
    aug=np.zeros((order+1,order+1),np.float64);aug[:order,:order]=a;aug[:order,order]=b
    z=expm(aug).astype(dtype);return z[:order,:order].copy(),z[:order,order].copy()

class LegendreContext:
    def __init__(self,order,window,channels,dtype=np.float64):
        if type(channels)is not int or not 1<=channels<=516:raise ValueError('bounded channels')
        self.a,self.b=matrices(order,window,dtype)
        self.state=np.zeros((order,channels),dtype=dtype)
        self.order=order;self.window=window;self.samples=0;self._powers={}
    def _value(self,x):
        if x is None:raise ValueError('unknown elapsed sample is not zero')
        v=np.asarray(x,dtype=self.state.dtype)
        if v.shape!=(self.state.shape[1],) or not np.isfinite(v).all():raise ValueError('finite explicit sample')
        return v
    def step(self,x):
        v=self._value(x);self.state=self.a@self.state+self.b[:,None]*v[None,:];self.samples+=1
    def advance_constant(self,x,n):
        v=self._value(x)
        if type(n)is not int or not 0<=n<=1000000:raise ValueError('bounded exact known constant interval')
        if not n:return
        if n not in self._powers:
            aug=np.zeros((self.order+1,self.order+1),dtype=self.state.dtype);aug[:-1,:-1]=self.a;aug[:-1,-1]=self.b;aug[-1,-1]=1
            q=np.linalg.matrix_power(aug,n)
            if len(self._powers)>=32:self._powers.clear()
            self._powers[n]=q
        mat=self._powers[n];self.state=mat[:-1,:-1]@self.state+mat[:-1,-1,None]*v;self.samples+=n
    def decoder(self,lag):
        if type(lag)is not int or not 0<=lag<self.window:raise ValueError('lag outside declared approximate window')
        return legvander(2*(lag+.5)/self.window-1,self.order-1).reshape(self.order)
    def observe(self,lag):
        if type(lag)is not int or not 0<=lag<min(self.window,self.samples):raise ValueError('no observed historical sample')
        return self.decoder(lag)@self.state

def impulse_response(a,b,n):
    x=b.copy();rows=[]
    for _ in range(n):rows.append(x.copy());x=a@x
    return np.stack(rows)

def impulse_decoder(a,b,window,lag,ridge=1e-8):
    # All coefficients are determined before any signal/label is observed.
    r=impulse_response(a,b,4*window)
    y=np.zeros(len(r));y[lag]=1
    return np.linalg.solve(r.T@r+ridge*np.eye(len(b)),r.T@y)

def exponentials(order,window):
    tau=np.geomspace(.5,window,order)
    a=np.exp(-1/tau);return np.diag(a),1-a

def batch_state(x,a,b):
    s=np.zeros((len(b),x.shape[1]),np.float64);rows=[]
    for v in x:s=a@s+b[:,None]*v[None,:];rows.append(s.copy())
    return np.stack(rows)
