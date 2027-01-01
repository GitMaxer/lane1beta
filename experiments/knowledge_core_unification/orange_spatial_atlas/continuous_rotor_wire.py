"""Finite continuous normalized-time rotor wire, independent of sample grid.
Quantized endpoints (uint16 normalized t), FP32 duration, FP32 quaternions.
No claim of true intermediate pose between observed measurements.
"""
from dataclasses import dataclass
import struct
import numpy as np
from scipy.spatial.transform import Rotation
from .adaptive_rotor_segments import SegmentPath

@dataclass(frozen=True)
class ContinuousRotorWire:
    duration:float
    ticks:tuple
    rotors:np.ndarray
    authority:bool=False
    def __post_init__(self):
        d=float(np.float32(self.duration))
        if not np.isfinite(d)or d<=0 or type(self.ticks)is not tuple or not self.ticks or len(self.ticks)>256 or self.ticks[-1]!=65535 or any(type(t)is not int or not 1<=t<=65535 for t in self.ticks)or any(x>=y for x,y in zip((0,)+self.ticks[:-1],self.ticks))or self.authority is not False:raise ValueError("strict normalized-time rotor endpoints")
        q=np.asarray(self.rotors,dtype='<f4')
        if q.shape!=(len(self.ticks),4) or not np.isfinite(q).all()or np.any(abs(np.linalg.norm(q.astype(float),axis=1)-1)>1e-5):raise ValueError("finite unit rotors")
        object.__setattr__(self,'duration',d);object.__setattr__(self,'rotors',np.frombuffer(q.tobytes(),dtype='<f4').reshape(q.shape))
    @classmethod
    def encode(cls,code,times):
        if type(code)is not SegmentPath:raise ValueError("observed segmented path")
        t=np.asarray(times,float)
        if t.shape!=(code.samples+1,)or not np.isfinite(t).all()or np.any(np.diff(t)<=0):raise ValueError("strict source time")
        d=t[-1]-t[0];u=(t[np.asarray(code.ends)]-t[0])/d
        return cls(d,tuple(map(int,np.rint(u*65535))),code.rotors)
    def wire(self):
        # C payload: duration + segment count + each uint16 endpoint and
        # 4 FP32 rotor values. Source chart/epoch wrapper is separate.
        a=np.empty(len(self.ticks),dtype=[('t','<u2'),('q','<f4',(4,))]);a['t']=self.ticks;a['q']=self.rotors
        return struct.pack('<fH',self.duration,len(self.ticks))+a.tobytes()
    @classmethod
    def parse(cls,b):
        if type(b)is not bytes or len(b)<24:raise ValueError("bounded exact time rotor wire")
        d,n=struct.unpack('<fH',b[:6])
        if not 1<=n<=256 or len(b)!=6+18*n:raise ValueError("exact wire size")
        a=np.frombuffer(b,dtype=[('t','<u2'),('q','<f4',(4,))],offset=6,count=n)
        z=cls(d,tuple(map(int,a['t'])),a['q'])
        if z.wire()!=b:raise ValueError("canonical time rotor wire")
        return z
    def evaluate(self,u):
        t=np.asarray(u,float)
        if t.ndim!=1 or not len(t)or not np.isfinite(t).all()or np.any(t<0)or np.any(t>1):raise ValueError("normalized finite query time")
        ends=np.asarray(self.ticks)/65535.;start=np.r_[0.,ends[:-1]]
        # Avoid float32 source-array write and preserve actual FP32 values.
        rot=Rotation.from_quat(self.rotors.astype(float));q=Rotation.identity();prefix=[]
        for r in rot:prefix.append(q.as_quat());q=r*q
        i=np.minimum(np.searchsorted(ends,t,side='left'),len(ends)-1)
        f=(t-start[i])/(ends[i]-start[i]);out=Rotation.from_rotvec(f[:,None]*rot.as_rotvec()[i])*Rotation.from_quat(np.asarray(prefix)[i])
        return out
