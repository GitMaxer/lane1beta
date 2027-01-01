"""Packed geometry-only lower factor. FP32 never contains source M values.
Actual current exact Gram rank/eigen proof comes from ordinary full factor;
quantized factor is a numerical candidate, exact lattice verification caller.
"""
from dataclasses import dataclass
from hashlib import sha256
from math import sqrt
from time import perf_counter_ns
from pathlib import Path
import ctypes,os
import numpy as np
from ..hkb.contract import require
from ..hkb.superposition import LIMIT
from ..purple_integer_residual_jan01.decoder import Layout,Factor,digest
from ..purple_incremental_factor_jan01.factor import Bounds,unpack,norm_inf
from ..purple_derived_gram_jan01.gram import gram_digest
_LIB=None;_META={}
def load():
    global _LIB
    if _LIB is None:
        t=perf_counter_ns();p=os.environ.get('PURPLE_PACKED_LIB');require(type(p)is str and Path(p).is_file(),'explicit trusted packed geometry kernel required');dll=ctypes.CDLL(p)
        for name in('purple_solve32','purple_solve64'):
            f=getattr(dll,name);f.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int];f.restype=ctypes.c_int
        _LIB=dll;_META.update(load_ns=perf_counter_ns()-t,library_bytes=Path(p).stat().st_size,library_sha256=sha256(Path(p).read_bytes()).hexdigest())
    return _LIB
def status():return dict(_META)
@dataclass(frozen=True,slots=True)
class Packed:
    layout:Layout
    lower:bytes
    precision:int
    low:float
    high:float
    condition:float
    quant_res:float
    direct:bool
    gram_sha:bytes
    parent:bytes
    pin:bytes
    def seal(self):return digest([self.layout.pin().hex(),sha256(self.lower).hexdigest(),self.precision,self.low,self.high,self.condition,self.quant_res,self.direct,self.gram_sha.hex(),self.parent.hex()])
    def intact(self):
        n=self.layout.r;return type(self.layout)is Layout and type(self.lower)is bytes and self.precision in(32,64)and type(self.direct)is bool and len(self.lower)==(0 if self.direct else n*(n+1)//2*(self.precision//8))and np.isfinite(self.low)and np.isfinite(self.high)and 0<self.low<=self.high<=LIMIT**2*self.low and np.isfinite(self.condition)and abs(self.condition*self.condition-self.high/self.low)<=1e-10*max(1.,self.high/self.low)and np.isfinite(self.quant_res)and 0<=self.quant_res<self.low and (self.precision==64 or(self.quant_res<=.01*self.low and self.high+self.quant_res<=LIMIT**2*(self.low-self.quant_res)))and type(self.gram_sha)is bytes and len(self.gram_sha)==32 and type(self.parent)is bytes and len(self.parent)==32 and self.pin==self.seal()
    def bytes(self):return self.layout.bytes()+len(self.lower)+160

def pack(f,b,G,precision):
    require(type(f)is Factor and type(b)is Bounds and b.valid(f)and precision in(32,64),'current original exact Gram factor proof');l=f.layout;h=gram_digest(G,l);qres=0.;lower=b''
    if not f.direct:
        L=unpack(f);dtype='<f4'if precision==32 else'<f8';lower=L[np.tril_indices(l.r)].astype(dtype).tobytes();q=np.zeros_like(L);q[np.tril_indices(l.r)]=np.frombuffer(lower,dtype).astype(float);g=G.astype(float)/l.width;qres=norm_inf(q@q.T-g);limit=min(.01*b.low,1e-4*max(1.,norm_inf(g)));require(np.isfinite(qres)and qres<b.low,'bounded packed factor residual')
        if precision==32:require(qres<=limit and b.high+qres<=LIMIT**2*(b.low-qres),'FP32 candidate quantization/condition refused')
    z=Packed(l,lower,precision,b.low,b.high,f.condition,qres,f.direct,h,f.pin,b'');z=Packed(z.layout,z.lower,z.precision,z.low,z.high,z.condition,z.quant_res,z.direct,z.gram_sha,z.parent,z.seal());require(z.intact(),'immutable packed geometry proof');return z

def solve(f,rhs):
    require(type(f)is Packed and f.intact()and not f.direct and type(rhs)is np.ndarray and rhs.dtype==np.float64 and rhs.shape==(f.layout.r,)and np.isfinite(rhs).all(),'bounded packed triangular candidate');dll=load();dtype='<f4'if f.precision==32 else'<f8';L=np.ascontiguousarray(np.frombuffer(f.lower,dtype),dtype=np.float32 if f.precision==32 else np.float64);out=np.empty_like(rhs);scratch=np.empty_like(rhs);rhs=np.ascontiguousarray(rhs);fn=dll.purple_solve32 if f.precision==32 else dll.purple_solve64;code=fn(L.ctypes.data,rhs.ctypes.data,out.ctypes.data,scratch.ctypes.data,f.layout.r);require(code==0 and np.isfinite(out).all(),'native packed triangular refused');return out
