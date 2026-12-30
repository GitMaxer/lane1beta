"""Conditional probability bounds for integer MAP, not native source authority."""
from __future__ import annotations
import numpy as np
from scipy.stats import binom

def distances(book):
    z=np.asarray(book)
    if z.ndim!=2 or len(z)<2 or z.shape[1]<1 or not np.all((z==1)|(z==-1)):
        raise ValueError('bipolar multi-entry book required')
    z=z.astype(np.int32)
    return (z.shape[1]-z@z.T)//2

def pair_tails(h,m,f=0,mode='exact'):
    h=np.asarray(h,dtype=np.int64)
    if m<1 or f<0 or np.any(h<0):raise ValueError('invalid load or distance')
    signal=h-2*np.minimum(h,f); n=h*(m-1)
    if mode=='exact':
        # B is count of positive noise summands. Tie deliberately counts as error.
        out=binom.cdf((n-signal)//2,n,.5)
    elif mode=='hoeffding':
        ratio=np.divide(np.maximum(signal,0)**2,2.*n,out=np.zeros_like(n,dtype=float),where=n>0)
        out=np.exp(-ratio);out=np.where(n==0,(signal<=0).astype(float),out)
    else:raise ValueError('unknown bound')
    return np.where(h==0,1.,out)

def target_bounds(h,m,f=0,mode='exact'):
    h=np.asarray(h)
    if h.ndim!=2 or h.shape[0]!=h.shape[1] or np.any(h!=h.T) or np.any(np.diag(h)!=0):raise ValueError('square symmetric distances required')
    t=pair_tails(h,m,f,mode);np.fill_diagonal(t,0.)
    return np.minimum(1.,t.sum(axis=1))

def admission(h,f,alpha=.05,mode='exact',maximum=10000):
    # The discrete binomial failure tail can oscillate with parity at small loads;
    # Scan (rather than assume exact monotonicity) through the first failing load.
    if not 0<alpha<1 or maximum<1:raise ValueError('invalid limits')
    for m in range(1,maximum+1):
        if target_bounds(h,m,f,mode).max()>alpha:return m-1
    return maximum
