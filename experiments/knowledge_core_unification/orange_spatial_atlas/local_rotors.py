"""A12: local Spin(3) block algebra, not full Clifford(64).

Signed quaternions represent composed rotors; q and -q differ as Spin
elements but have identical SO(3) vector action. A path's topology/source
receipt is not encoded by its endpoint rotor. No language/native authority.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import immutable


def _q(q):
    z=np.asarray(q,dtype=float)
    if z.ndim<1 or z.shape[-1]!=4 or not np.isfinite(z).all() or np.any(abs(np.linalg.norm(z,axis=-1)-1)>1e-10):
        raise ValueError("finite unit quaternion wxyz")
    return z

def _v(v):
    z=np.asarray(v,dtype=float)
    if z.ndim<1 or z.shape[-1]!=3 or not np.isfinite(z).all():raise ValueError("finite 3-vector")
    return z

def axis_angle(axis,angle):
    a=_v(axis);t=np.asarray(angle,dtype=float)
    n=np.linalg.norm(a,axis=-1,keepdims=True)
    if np.any(n<=1e-15)or not np.isfinite(t).all():raise ValueError("axis and finite angle required")
    a=a/n;half=t/2
    return np.concatenate((np.broadcast_to(np.cos(half)[...,None],np.broadcast_shapes(a.shape[:-1],t.shape)+(1,)),
        a*np.sin(half)[...,None]),axis=-1)

def multiply(q,p):
    q,p=_q(q),_q(p);a,b=q[...,:1],p[...,:1];u,v=q[...,1:],p[...,1:]
    out=np.concatenate((a*b-np.sum(u*v,axis=-1,keepdims=True),a*v+b*u+np.cross(u,v)),axis=-1)
    return out/np.linalg.norm(out,axis=-1,keepdims=True)

def inverse(q):
    return _q(q)*np.array([1.,-1.,-1.,-1.])

def act(q,v):
    q,v=_q(q),_v(v);u=q[...,1:];t=2*np.cross(u,v)
    return v+q[...,:1]*t+np.cross(u,t)

def angular_error(q,p,*,spin=False):
    a=np.sum(_q(q)*_q(p),axis=-1)
    if not spin:a=abs(a)
    return 2*np.arccos(np.clip(a,-1.,1.))

def from_matrix(R):
    m=np.asarray(R,dtype=float)
    if m.shape!=(3,3) or not np.isfinite(m).all()or not np.allclose(m.T@m,np.eye(3),atol=1e-10,rtol=0)or abs(np.linalg.det(m)-1)>1e-10:
        raise ValueError("proper orthogonal map")
    q=Rotation.from_matrix(m).as_quat()
    return np.r_[q[3],q[:3]]

def to_matrix(q):
    z=_q(q)
    if z.shape!=(4,):raise ValueError("single rotor")
    return Rotation.from_quat(np.r_[z[1:],z[0]]).as_matrix()

@dataclass(frozen=True,init=False,eq=False)
class RotorField:
    """16 four-coordinate blocks = 64D, 6/6/4 roles as one possible layout."""
    values:np.ndarray
    support:tuple[bool,...]
    def __init__(self,values,support):
        q=_q(values);m=tuple(support)
        if q.shape!=(16,4)or len(m)!=16 or any(type(v)is not bool for v in m):
            raise ValueError("16 explicit local supports")
        if not np.all(q[np.logical_not(m)]==[1.,0.,0.,0.]):raise ValueError("inactive blocks must be identity")
        object.__setattr__(self,"values",immutable(q));object.__setattr__(self,"support",m)

    @classmethod
    def identity(cls):
        return cls(np.tile([1.,0.,0.,0.],(16,1)),(False,)*16)

    def compose(self,previous):
        """self after previous; exact untouched blocks (no global norm)."""
        if type(previous)is not RotorField:raise ValueError("rotor field")
        a=np.asarray(self.support);b=np.asarray(previous.support)
        z=previous.values.copy();only=a&~b;both=a&b
        z[only]=self.values[only];z[both]=multiply(self.values[both],previous.values[both])
        return RotorField(z,tuple(map(bool,a|b)))

    def apply(self,v):
        x=_v(v)
        if x.shape[-2:]!=(16,3):raise ValueError("16 local vectors")
        m=np.asarray(self.support);out=x.copy()
        out[...,m,:]=act(self.values[m],x[...,m,:])
        return out

    def invert(self):
        z=self.values.copy();m=np.asarray(self.support);z[m]=inverse(z[m])
        return RotorField(z,self.support)

@dataclass(frozen=True,eq=False)
class FittedRotation:
    rotor:np.ndarray
    singular:np.ndarray
    fit_rms:float

def fit_rotation(x,y):
    """Kabsch on independently observed paired 3D vectors, proper rotation.
    Strict full rank; no inference of unobservable axis from collinear data.
    """
    a,b=_v(x),_v(y)
    if a.ndim!=2 or a.shape!=b.shape or len(a)<3:raise ValueError("paired independent 3D observations")
    H=b.T@a;u,s,v=np.linalg.svd(H)
    if s[0]<=1e-15 or s[-1]<=s[0]*1e-6:raise ValueError("unidentifiable rank")
    D=np.eye(3);D[-1,-1]=np.linalg.det(u@v);R=u@D@v
    q=from_matrix(R);pred=act(q,a)
    return FittedRotation(immutable(q),immutable(s),float(np.sqrt(np.mean(np.sum((pred-b)**2,axis=1)))))
