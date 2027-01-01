"""Bounded chronological SO(3) path compression (local Spin(3) rotors).
Observed path only; adaptive segmentation minimizes a trajectory
reconstruction error, not future prediction or an external pose estimate.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import immutable

def prefix(steps):
    d=np.asarray(steps,dtype=float)
    if d.ndim!=2 or d.shape[1]!=3 or not 1<=len(d)<=65535 or not np.isfinite(d).all():raise ValueError("finite measured rotation increments")
    q=Rotation.identity();out=[q.as_quat()]
    for r in Rotation.from_rotvec(d):q=r*q;out.append(q.as_quat())
    return Rotation.from_quat(np.stack(out))

def relative(p,a,b):
    return p[b]*p[a].inv()
def segment_error(p,a,b):
    q=relative(p,a,b);f=np.arange(b-a+1)/(b-a)
    v=Rotation.from_rotvec(f[:,None]*q.as_rotvec())*p[a]
    return (v*p[a:b+1].inv()).magnitude()
@dataclass(frozen=True)
class SegmentPath:
    ends:tuple
    rotors:np.ndarray
    samples:int
    authority:bool=False
    def __post_init__(self):
        if type(self.samples)is not int or not 1<=self.samples<=65535 or type(self.ends)is not tuple or not self.ends or any(type(x)is not int for x in self.ends)or self.ends[-1]!=self.samples or any(a>=b for a,b in zip((0,)+self.ends[:-1],self.ends)):raise ValueError('ordered segment endpoints')
        q=np.asarray(self.rotors,dtype=float)
        if q.shape!=(len(self.ends),4) or not np.isfinite(q).all()or np.any(abs(np.linalg.norm(q,axis=1)-1)>1e-5)or self.authority is not False:raise ValueError('finite unit rotor path')
        object.__setattr__(self,'rotors',immutable(q))
    def reconstruct(self):
        q=Rotation.identity();prev=0;rows=[q.as_quat()]
        for end,r in zip(self.ends,Rotation.from_quat(self.rotors.copy())):
            f=np.arange(1,end-prev+1)/(end-prev)
            rows.extend((Rotation.from_rotvec(f[:,None]*r.as_rotvec())*q).as_quat())
            q=r*q;prev=end
        return Rotation.from_quat(np.stack(rows))
    @property
    def payload_bytes_fp32(self):return 18*len(self.ends) # 4 fp32 quaternion + uint16 end index

def encode(p,blocks,*,adaptive=False):
    n=len(p)-1
    if type(blocks)is not int or not 1<=blocks<=n or n>65535 or type(adaptive)is not bool:raise ValueError("bounded exact segment budget")
    if adaptive:
        parts=[(0,n)]
        # Split the part with highest actual observed geodesic residual, at
        # its most discrepant interior index; never consult a held label.
        for _ in range(blocks-1):
            ranked=[]
            for a,b in parts:
                if b-a>1:
                    e=segment_error(p,a,b)[1:-1];i=int(e.argmax())+a+1;ranked.append((float(e.max()),-a,a,b,i))
            _,_,a,b,i=max(ranked);parts.remove((a,b));parts.extend(((a,i),(i,b)));parts.sort()
    else:
        cut=np.linspace(0,n,blocks+1,dtype=int);parts=list(zip(cut[:-1],cut[1:]))
    q=np.stack([relative(p,a,b).as_quat()for a,b in parts])
    return SegmentPath(tuple(int(b)for a,b in parts),immutable(q),n)

def commuter(steps,ends):
    p=0;q=Rotation.identity();rows=[q.as_quat()]
    for b in ends:
        f=np.arange(1,b-p+1)/(b-p);v=np.asarray(steps)[p:b].sum(0).astype(np.float32).astype(float)
        rows.extend((Rotation.from_rotvec(f[:,None]*v)*q).as_quat());q=Rotation.from_rotvec(v)*q;p=b
    return Rotation.from_quat(np.stack(rows))
