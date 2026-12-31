"""Model-specific thin isometry for a native projected event vector."""
from __future__ import annotations
from hashlib import sha256
import numpy as np

def pin(x):
    a=np.ascontiguousarray(x,dtype='<f8')
    return sha256(str(a.shape).encode()+a.tobytes()).hexdigest()

class MeshFactor:
    def __init__(self,W,*,expected_pin=None):
        W=np.asarray(W,dtype=float)
        if W.shape!=(128,256) or not np.isfinite(W).all():raise ValueError('native encoder shape')
        self.pin=pin(W)
        if expected_pin is not None and self.pin!=expected_pin:raise ValueError('stale encoder')
        U,s,V=np.linalg.svd(W,full_matrices=False)
        # Keep every numerical direction; no truncation of small modes.
        self.left=np.frombuffer(np.ascontiguousarray(U*s,dtype="<f8").tobytes(),dtype="<f8").reshape(128,128)
        self.right=np.frombuffer(np.ascontiguousarray(V,dtype="<f8").tobytes(),dtype="<f8").reshape(128,256)
        self.singular=s
        self._left_pin=pin(self.left);self._right_pin=pin(self.right)
    def verify(self,W):
        return pin(W)==self.pin and pin(self.left)==self._left_pin and pin(self.right)==self._right_pin
    def encode(self,x):
        a=np.asarray(x,float)
        if a.shape[-1]!=128 or not np.isfinite(a).all():raise ValueError('population shape')
        return a@self.left
    def decode(self,z):
        a=np.asarray(z,float)
        if a.shape[-1] not in (128,256) or not np.isfinite(a).all():raise ValueError('intrinsic coordinate shape')
        if a.shape[-1]==128:return a@self.right
        return np.concatenate((a[...,:128]@self.right,a[...,128:]@self.right),axis=-1)

def frames(a,winners):
    a=np.asarray(a,float);w=np.asarray(winners)
    if a.ndim!=2 or a.shape[1]!=128 or w.shape!=(len(a),):raise ValueError('frame shape')
    return a*(w>0)[:,None]

def windows(v,width):
    if width==128:return v[3::4]
    if width==256:return np.array([np.r_[v[i-2],v[i]] for i in range(3,len(v),4)])
    raise ValueError('intrinsic window width')
