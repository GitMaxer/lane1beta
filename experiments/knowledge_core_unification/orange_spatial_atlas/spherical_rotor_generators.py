"""Finite local SO3 generators in real spherical harmonic coordinates.
Analytic angular momentum recurrence, no learned interpolation or full
Clifford algebra. Row action convention T(B*A)=T(A)T(B).
"""
from functools import lru_cache
import math
import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation
from .spherical_atlas import SphericalBand

@lru_cache(maxsize=22)
def generators(l):
    if type(l)is not int or not 0<=l<=21:raise ValueError('bounded degree')
    n=2*l+1;m=np.arange(-l,l+1,dtype=float);Jz=np.diag(m).astype(complex);Jp=np.zeros((n,n),complex)
    for k in range(n-1):Jp[k+1,k]=np.sqrt(l*(l+1)-m[k]*(m[k]+1))
    Jm=Jp.conj().T;Jx=(Jp+Jm)/2;Jy=(Jp-Jm)/(2j)
    # Columns express the real basis of spherical_atlas.degree in the
    # conventional complex harmonics. Negative m uses +imaginary part.
    U=np.zeros((n,n),complex);U[l,l]=1
    for k in range(1,l+1):
        U[l+k,l+k]=1/np.sqrt(2);U[l-k,l+k]=(-1)**k/np.sqrt(2)
        U[l+k,l-k]=-1j/np.sqrt(2);U[l-k,l-k]=1j*(-1)**k/np.sqrt(2)
    raw=np.stack([U.conj().T@(1j*J)@U for J in (Jx,Jy,Jz)])
    if np.max(abs(raw.imag))>1e-12:raise AssertionError('unexpected complex residual')
    G=raw.real;G=(G-G.transpose(0,2,1))/2
    # Immutable cached generator array.
    return np.frombuffer(G.tobytes(),dtype=np.float64).reshape(G.shape)
def generator(l,rotvec):
    r=np.asarray(rotvec,float)
    if r.shape!=(3,)or not np.isfinite(r).all():raise ValueError('finite rotation vector')
    return np.tensordot(r,generators(l),axes=1)
def block(l,rotvec):return expm(generator(l,rotvec))
def order_bound(x,tol,max_order=64):
    # Taylor remainder upper bound e^x x^(k+1)/(k+1)! for operator norm
    # x=l||rotvec||, ignoring finite precision roundoff.
    if not np.isfinite(x)or x<0 or not 0<tol<1:raise ValueError('positive error tolerance')
    if x==0:return 0
    if x>20:return None
    t=math.exp(x)
    for k in range(max_order+1):
        t*=x/(k+1)
        if t<=tol:return k
    return None
def apply_band(band,values,rotvec,*,taylor=False,tol=1e-12):
    if type(band)is not SphericalBand or type(taylor)is not bool:raise ValueError('exact band and method')
    z=np.asarray(values,float);out=z.copy();i=0;counts=[]
    r=np.asarray(rotvec,float)
    for l in range(band.lo,band.hi+1):
        j=i+2*l+1;M=generator(l,r);x=l*float(np.linalg.norm(r));k=order_bound(x,tol)if taylor else None
        if k is None:
            out[...,i:j]=z[...,i:j]@expm(M);counts.append(-1)
        else:
            term=z[...,i:j].copy();v=term.copy()
            for a in range(1,k+1):
                term=(term@M)/a;v+=term
            out[...,i:j]=v;counts.append(k)
        i=j
    if z.shape[-1]!=i+band.pad:raise ValueError('band width')
    return out,tuple(counts)
