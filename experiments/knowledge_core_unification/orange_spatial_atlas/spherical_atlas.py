"""Bounded real spherical spectral geometry on S2, not full SO3/Clifford.
Each degree carries an irreducible rotation block; invariant metric is a
nonnegative Legendre expansion. Geometry is derived, not source authority.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import eval_legendre
try:
    from scipy.special import sph_harm_y as _sph_harm
except ImportError:  # Older SciPy uses azimuth before polar angle.
    from scipy.special import sph_harm as _old_sph_harm
    def _sph_harm(l,m,theta,phi):return _old_sph_harm(m,l,phi,theta)
from scipy.spatial.transform import Rotation

def _directions(x):
    a=np.asarray(x,float)
    if a.ndim!=2 or a.shape[1]!=3 or not np.isfinite(a).all()or np.any(np.linalg.norm(a,axis=1)<1e-12):raise ValueError('finite nonzero directions')
    return a/np.linalg.norm(a,axis=1,keepdims=True)
def degree(x,l):
    if type(l)is not int or not 0<=l<=21:raise ValueError('bounded degree')
    v=_directions(x);theta=np.arccos(np.clip(v[:,2],-1,1));phi=np.arctan2(v[:,1],v[:,0])
    rows=[]
    for m in range(-l,l+1):
        a=_sph_harm(l,abs(m),theta,phi)
        if m<0:rows.append(np.sqrt(2)*a.imag)
        elif m>0:rows.append(np.sqrt(2)*a.real)
        else:rows.append(a.real)
    return np.stack(rows,axis=1)*np.sqrt(4*np.pi/(2*l+1))
def kernel_matrix(dot,lo,hi):
    return np.stack([eval_legendre(l,np.clip(dot,-1,1))for l in range(lo,hi+1)],axis=1)
@dataclass(frozen=True)
class SphericalBand:
    lo:int
    hi:int
    weights:tuple
    pad:int=0
    authority:bool=False
    def __post_init__(self):
        if type(self.lo)is not int or type(self.hi)is not int or not 0<=self.lo<=self.hi<=21 or type(self.pad)is not int or not 0<=self.pad<=28 or self.authority is not False:raise ValueError('bounded degree band')
        if type(self.weights)is not tuple or len(self.weights)!=self.hi-self.lo+1 or any(type(w)is not float or not np.isfinite(w)or w<0 for w in self.weights)or abs(sum(self.weights)-1)>1e-10:raise ValueError('nonnegative unit spectrum')
    def encode(self,x):
        blocks=[np.sqrt(w)*degree(x,l)for l,w in zip(range(self.lo,self.hi+1),self.weights)]
        z=np.concatenate(blocks,axis=1);return np.pad(z,((0,0),(0,self.pad)))
    def kernel(self,x,y):
        d=np.sum(_directions(x)*_directions(y),axis=1)
        return kernel_matrix(d,self.lo,self.hi)@np.asarray(self.weights)
def fibonacci(n):
    k=np.arange(n);z=1-2*(k+.5)/n;phi=k*(np.pi*(3-np.sqrt(5)));r=np.sqrt(1-z*z)
    return np.c_[r*np.cos(phi),r*np.sin(phi),z]
def rotation_block(R,l):
    # Deterministic overdetermined harmonic interpolation, NOT learned
    # network readout; numerical representation of specified rotation.
    if not isinstance(R,Rotation)or not R.single:raise ValueError('single SO3 rotation')
    x=fibonacci(max(64,6*(2*l+1)));a=degree(x,l);b=degree(R.apply(x),l)
    T=np.linalg.lstsq(a,b,rcond=None)[0]
    return T
def rotate_code(band,values,R):
    z=np.asarray(values,float);out=z.copy();i=0
    for l in range(band.lo,band.hi+1):
        j=i+2*l+1;out[...,i:j]=z[...,i:j]@rotation_block(R,l);i=j
    if z.shape[-1]!=i+band.pad:raise ValueError('band width')
    return out
