"""Experimental CPU fused packed Q4 scorer; explicit local binary path only."""
from pathlib import Path
import ctypes
import numpy as np
from packed_quadrature import PackedQ4,decode,pack

def planes(x):
    if x.ndim!=1 or x.dtype.kind!='i' or len(x)==0 or np.any(np.abs(x.astype(np.int64))>32768):raise ValueError('signed phase planes')
    x=x.astype(np.int32);n=int(np.abs(x).max()).bit_length()+1
    p=((x[None,:]>>np.arange(n,dtype=np.int32)[:,None])&1).astype(np.uint8)
    used=np.any(p,axis=1);w=1<<np.arange(n,dtype=np.int64);w[-1]*=-1
    return np.ascontiguousarray(pack(p)[used]),np.ascontiguousarray(w[used])

class NativePackedQ4(PackedQ4):
    def __init__(self,book,binary):
        super().__init__(book);self.lib=ctypes.CDLL(str(Path(binary).resolve(strict=True)));self.kernel=self.lib.lane_q4_scores
        arr=np.ctypeslib.ndpointer(np.uint64,flags='C_CONTIGUOUS');sarr=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS');size=ctypes.c_size_t
        self.kernel.argtypes=[arr,arr,arr,arr,sarr,sarr,size,size,size,size,ctypes.c_int64,sarr];self.kernel.restype=None
    def score(self,u,v,key):
        a,b=decode(u,v,key)
        if len(a)!=self.dim:raise ValueError('bad Q4 dimension')
        pu,wu=planes(a);pv,wv=planes(b);s=int(a.sum(dtype=np.int64)+b.sum(dtype=np.int64))
        if s%2:raise ValueError('invalid Q4 accumulator parity')
        out=np.empty(len(self.u),dtype=np.int64)
        self.kernel(self.u,self.v,pu,pv,wu,wv,len(self.u),self.u.shape[1],len(wu),len(wv),s//2,out)
        return out
