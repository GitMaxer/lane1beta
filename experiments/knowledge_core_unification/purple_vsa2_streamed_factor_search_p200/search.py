"""Standalone exact factor search. Holds only primitive packed left books."""
import ctypes as C
import itertools,subprocess,tempfile
from pathlib import Path
import numpy as np
from ..purple_vsa2_packed_factor_search_p199.search import pack
_lib=None

def lib():
    global _lib
    if _lib is None:
        src=Path(__file__).with_name('packed.c')
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'kernel.so';subprocess.run(['gcc','-O3','-march=native','-fPIC','-shared',str(src),'-o',str(out)],check=True);_lib=C.CDLL(str(out))
        p=C.POINTER(C.c_uint64);s=C.c_size_t;i=C.c_int
        _lib.packed_top2.argtypes=[p,p,p,s,s,s,s,p,p,p,i,i,C.POINTER(s),C.POINTER(i),C.POINTER(i)];_lib.packed_top2.restype=i
    return _lib

class Search:
    def __init__(self,books):
        if len(books)!=5:raise ValueError('five factors required')
        raw=[];widths=set()
        for b in books:
            b=np.asarray(b);widths.add(b.shape[-1]);
            if b.ndim!=2 or len(b)<1 or not np.isin(b,[-1,1]).all():raise ValueError('non-bipolar codebook')
            raw.append(pack(b<0))
        if len(widths)!=1:raise ValueError('different widths')
        self.actor,self.patient=raw[:2];self.right_sizes=tuple(map(len,raw[2:]));self.right=np.ascontiguousarray((raw[2][:,None,None,:]^raw[3][None,:,None,:]^raw[4][None,None,:,:]).reshape(-1,self.actor.shape[-1]));self.nw=self.actor.shape[-1];self.n=len(self.right);lib()
    @property
    def bytes(self):return self.actor.nbytes+self.patient.nbytes+self.right.nbytes
    @property
    def pairs(self):return len(self.actor)*len(self.patient)*len(self.right)
    def decode(self,i):
        j,r=divmod(i,self.n);a,b=divmod(j,len(self.patient));c,r=divmod(r,self.right_sizes[1]*self.right_sizes[2]);d,e=divmod(r,self.right_sizes[2]);return a,b,c,d,e
    def solve(self,q):
        q=np.asarray(q);D=len(q)
        if q.ndim!=1 or D!=self.nw*64 or not np.isin(q,[-2,-1,0,1,2]).all():raise ValueError('invalid query')
        x=pack(q<0);one=pack(np.abs(q)==1);two=pack(np.abs(q)==2);base=int(np.abs(q).sum());weighted=3 if one.any() and two.any() else 2 if two.any() else 1
        def ptr(a):return a.ctypes.data_as(C.POINTER(C.c_uint64))
        winner=C.c_size_t();hi=C.c_int();lo=C.c_int();r=lib().packed_top2(ptr(self.actor),ptr(self.patient),ptr(self.right),len(self.actor),len(self.patient),len(self.right),self.nw,ptr(x),ptr(one),ptr(two),base,weighted,C.byref(winner),C.byref(hi),C.byref(lo))
        if r:raise RuntimeError('invalid native search')
        return (self.decode(winner.value) if hi.value>=.5*D and hi.value-lo.value>=.15*D else None),hi.value,lo.value
