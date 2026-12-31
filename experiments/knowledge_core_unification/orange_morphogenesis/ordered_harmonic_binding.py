"""M428 nested Fourier views of ordered native BPE source frames.
Position is a reversible module-local phase rotation, not an external
answer mask. A single bundled hypervector is approximate; exact ordered
source addresses are still the authority and measured separately.
"""
from __future__ import annotations
import numpy as np
from ziwago.core import harmonic_microzones as h

# HMT-1 anchor frequencies preserved, extend using fixed unused frequencies.
FREQ=tuple(h.FREQUENCIES)+tuple(k for k in range(1,128)if k not in h.FREQUENCIES)
ODD=np.array([17,31,43,59,71,97,113,127],dtype=np.int64)

def encode(bins,planes):
    z=h._canonical_bins(bins);shape=z.shape[:-2];flat=z.reshape(-1,8,5);fs=np.asarray(FREQ[:planes]);theta=2*np.pi*(np.arange(256)[:,None]*fs[None,:]%256)/256;basis=np.stack((np.cos(theta),np.sin(theta)),axis=-1)*np.sqrt(2/256)
    out=np.empty((len(flat),8,2*planes),dtype=np.float64)
    for i in range(0,len(flat),512):out[i:i+512]=basis[flat[i:i+512]].sum(-3).reshape(-1,8,2*planes)
    return out.reshape(shape+(8,2*planes))

def shift(pos):
    if type(pos)is not int or not 0<=pos<256:raise ValueError('explicit bounded position')
    return pos*ODD%256

def rotate(vec,planes,pos,*,inverse=False):
    v=np.asarray(vec,dtype=np.float64)
    if v.shape[-2:]!=(8,2*planes)or not np.isfinite(v).all():raise ValueError('finite nested harmonic field')
    s=shift(pos)*(-1 if inverse else 1);theta=2*np.pi*(s[:,None]*np.asarray(FREQ[:planes])[None,:]%256)/256;c=np.cos(theta);t=np.sin(theta);p=v.reshape(v.shape[:-1]+(planes,2));a,b=p[...,0],p[...,1]
    return np.stack((a*c-b*t,a*t+b*c),-1).reshape(v.shape)

def bundle(items,planes):
    x=np.asarray(items)
    if x.ndim!=3 or x.shape[1:]!=(8,2*planes)or not 1<=len(x)<256:raise ValueError('ordered frame required')
    return np.sum([rotate(v,planes,i)for i,v in enumerate(x)],axis=0)

def sparse_bundle(bins):
    z=h._canonical_bins(bins)
    if z.ndim!=3 or not 1<=len(z)<256:raise ValueError('explicit ordered source frame')
    x=np.zeros((8,256),dtype=np.int16)
    for i,v in enumerate(z):np.add.at(x,(np.arange(8)[:,None],h.shift_bins(v,shift(i))),1)
    return x
