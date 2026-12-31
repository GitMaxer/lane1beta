"""Streaming exact bipolar query scores; native CPU popcount implementation."""
import ctypes as C
import os,subprocess,tempfile,time
from pathlib import Path
import numpy as np
from ..purple_vsa2_certified_factor_search_p198.search import Search as Dense

def pack(x):
    x=np.asarray(x,dtype=np.uint8)
    if x.shape[-1]%64:raise ValueError('width must be multiple of 64')
    return np.ascontiguousarray(np.packbits(x,axis=-1,bitorder='little')).view(np.uint64)

_lib=None

def lib():
    global _lib
    if _lib is None:
        src=Path(__file__).with_name('packed.c')
        # Compile from the exact published source, into a per-process temp path.
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'kernel.so';subprocess.run(['gcc','-O3','-march=native','-fPIC','-shared',str(src),'-o',str(out)],check=True)
            _lib=C.CDLL(str(out))
        p=C.POINTER(C.c_uint64);s=C.c_size_t; i=C.c_int
        _lib.packed_top2.argtypes=[p,p,s,s,s,p,p,p,i,i,C.POINTER(s),C.POINTER(i),C.POINTER(i)]
        _lib.packed_top2.restype=i
    return _lib

class Search(Dense):
    def __init__(self,books):
        super().__init__(books);self.pA=pack(self.A<0);self.pB=pack(self.B<0);self.nw=self.pA.shape[-1];lib()
    def packed(self,q):
        q=np.asarray(q);D=len(q)
        if D!=self.nw*64 or not np.isin(q,[-2,-1,0,1,2]).all():raise ValueError('invalid query')
        x=pack(q<0);one=pack(np.abs(q)==1);two=pack(np.abs(q)==2);base=int(np.abs(q).sum());weighted=3 if one.any() and two.any() else 2 if two.any() else 1
        def ptr(a):return a.ctypes.data_as(C.POINTER(C.c_uint64))
        winner=C.c_size_t();hi=C.c_int();lo=C.c_int();r=lib().packed_top2(ptr(self.pA),ptr(self.pB),len(self.pA),len(self.pB),self.nw,ptr(x),ptr(one),ptr(two),base,weighted,C.byref(winner),C.byref(hi),C.byref(lo))
        if r:raise RuntimeError('invalid native search')
        return (self.decode(winner.value) if hi.value>=.5*D and hi.value-lo.value>=.15*D else None),hi.value,lo.value
    def full(self,q):
        D=len(q);v=((self.A*q)@self.B.T).reshape(-1);assert np.array_equal(v,np.rint(v));i=int(np.argmax(v));a=int(v[i]);b=int(np.partition(v,-2)[-2]);return self.decode(i) if a>=.5*D and a-b>=.15*D else None,a,b
