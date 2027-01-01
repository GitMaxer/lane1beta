"""A15: 16 local temporal rotors, signed Spin coordinates and path topology.

A 64D explicit code of measured angular increments; the SO(3) endpoint
is exactly the ordered product (mod numerical precision). A segment loses
within-segment trajectory identity. No external source auth.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from .local_rotors import multiply,act,inverse,_q
from .geometry import immutable


def _steps(x):
    v=np.asarray(x,dtype=float)
    if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or len(v)>65535:raise ValueError("bounded measured angular increments [n,3]")
    return v

def product(steps):
    d=_steps(steps);q=np.array([1.,0.,0.,0.])
    if len(d):
        r=Rotation.from_rotvec(d.copy()).as_quat(canonical=False)
        for z in r:q=multiply(np.r_[z[3],z[:3]],q)
    return q

@dataclass(frozen=True,init=False,eq=False)
class TemporalRotorPath:
    segments:np.ndarray
    counts:tuple[int,...]
    def __init__(self,segments,counts):
        q=_q(segments);c=tuple(counts)
        if q.shape!=(16,4)or len(c)!=16 or any(type(v)is not int or not 0<=v<=65535 for v in c)or not 1<=sum(c)<=65535:
            raise ValueError("16 segment rotors and bounded counts")
        if not np.all(q[np.asarray(c)==0]==[1.,0.,0.,0.]):raise ValueError("empty segment must be identity")
        object.__setattr__(self,"segments",immutable(q));object.__setattr__(self,"counts",c)

    @classmethod
    def encode(cls,steps):
        d=_steps(steps)
        if not len(d):raise ValueError("nonempty measured path")
        blocks=np.array_split(d,16)
        return cls(np.stack([product(x)for x in blocks]),tuple(map(len,blocks)))

    def endpoint(self):
        q=np.array([1.,0.,0.,0.])
        for z in self.segments:q=multiply(z,q)
        return q

    def apply(self,v):
        return act(self.endpoint(),v)

    def revise_segment(self,index,steps):
        d=_steps(steps)
        if type(index)is not int or not 0<=index<16 or len(d)!=self.counts[index]:
            raise ValueError("same segment slot/count required")
        z=self.segments.copy();z[index]=product(d)
        return TemporalRotorPath(z,self.counts)

    def reverse_order(self):
        """Reverse segment order only; distinct from reversing raw samples."""
        return TemporalRotorPath(self.segments[::-1],self.counts[::-1])

    def undo(self,v):
        return act(inverse(self.endpoint()),v)
