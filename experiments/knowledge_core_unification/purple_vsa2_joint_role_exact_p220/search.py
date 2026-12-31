"""Exact streaming sum of joint and independent role scores (no dense matrix)."""
import ctypes as C,subprocess,tempfile
from pathlib import Path
import numpy as np
from ..purple_vsa2_streamed_factor_search_p200.search import pack
from ..purple_vsa2_role_partitioned_search_p218.roles import Roles
_lib=None

def lib():
    global _lib
    if _lib is None:
        src=Path(__file__).with_name('packed.c')
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'kernel.so';subprocess.run(['gcc','-O3','-march=native','-fPIC','-shared',str(src),'-o',str(out)],check=True);_lib=C.CDLL(str(out))
        p=C.POINTER(C.c_uint64);ip=C.POINTER(C.c_int);s=C.c_size_t;i=C.c_int;_lib.packed_top2.argtypes=[p,p,p,s,s,s,s,ip,ip,p,p,p,i,i,C.POINTER(s),C.POINTER(i),C.POINTER(i)];_lib.packed_top2.restype=i
    return _lib

class Exact(Roles):
    def __init__(self,arrays,width,seed):
        super().__init__(arrays,width,seed);self.pa=pack(self.jbook[0]<0);self.pb=pack(self.jbook[1]<0);self.pc=pack(self.right<0);lib()
    def decode(self,index):
        n=len(self.right);j,r=divmod(index,n);a,b=divmod(j,len(self.pb));c,r=divmod(r,self.shape[1]*self.shape[2]);d,e=divmod(r,self.shape[2]);return a,b,c,d,e
    def exact(self,q):
        if q.shape!=(self.width,) or not np.isin(q,[-2,-1,0,1,2]).all():raise ValueError('invalid bound query')
        q0=q[:self.j];a=np.ascontiguousarray(self.rbook[0].astype(np.int32)@q[self.j:self.j+self.r].astype(np.int32));b=np.ascontiguousarray(self.rbook[1].astype(np.int32)@q[-self.r:].astype(np.int32));x=pack(q0<0);one=pack(np.abs(q0)==1);two=pack(np.abs(q0)==2);base=int(np.abs(q0).sum());weighted=3 if one.any() and two.any() else 2 if two.any() else 1
        def ptr(a):return a.ctypes.data_as(C.POINTER(C.c_uint64))
        def iptr(a):return a.ctypes.data_as(C.POINTER(C.c_int))
        winner=C.c_size_t();hi=C.c_int();lo=C.c_int();r=lib().packed_top2(ptr(self.pa),ptr(self.pb),ptr(self.pc),len(self.pa),len(self.pb),len(self.pc),self.pa.shape[-1],iptr(a),iptr(b),ptr(x),ptr(one),ptr(two),base,weighted,C.byref(winner),C.byref(hi),C.byref(lo))
        if r:raise RuntimeError('invalid exact role search')
        return self.decode(winner.value),hi.value,lo.value
    def dense(self,q):
        # Strong independent reference, used only selected oracle probes.
        A=(self.jbook[0][:,None,:]*self.jbook[1][None,:,:]).reshape(-1,self.j).astype(np.float32);B=self.right.astype(np.float32);a=self.rbook[0].astype(np.float32)@q[self.j:self.j+self.r];b=self.rbook[1].astype(np.float32)@q[-self.r:];scores=((A*q[:self.j])@B.T)+(a[:,None]+b[None,:]).reshape(-1,1);z=scores.reshape(-1);i=int(z.argmax());return self.decode(i),int(z[i]),int(np.partition(z,-2)[-2])
    def solve_exact(self,q):
        k,hi,lo=self.exact(q)
        if hi<.5*self.width or hi-lo<.15*self.width:return None,hi,lo
        joints=np.prod(np.stack([v[j] for v,j in zip(self.jbook,k)]),axis=0,dtype=np.int16);blocks=(joints,self.rbook[0][k[0]],self.rbook[1][k[1]]);queries=(q[:self.j],q[self.j:self.j+self.r],q[-self.r:]);
        for b,v in zip(blocks,queries):
            gg=len(b)*3//4
            if int(b[:gg]@v[:gg])<.5*gg or int(b[gg:]@v[gg:])<.5*(len(b)-gg):return None,hi,lo
        return k,hi,lo
