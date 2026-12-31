"""One exact streaming pass over the shared full-width factor bits."""
import ctypes as C,subprocess,tempfile
from pathlib import Path
import numpy as np
from ..purple_vsa2_streamed_factor_search_p200.search import Search as Base,pack
_lib=None

def lib():
    global _lib
    if _lib is None:
        src=Path(__file__).with_name('packed.c')
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'kernel.so';subprocess.run(['gcc','-O3','-march=native','-fPIC','-shared',str(src),'-o',str(out)],check=True);_lib=C.CDLL(str(out))
        p=C.POINTER(C.c_uint64);s=C.c_size_t;i=C.c_int;ip=C.POINTER(i);_lib.packed_dual_top2.argtypes=[p,p,p,s,s,s,s,p,p,p,ip,i,C.POINTER(s),ip,ip,C.POINTER(s)];_lib.packed_dual_top2.restype=i
    return _lib
class Shared(Base):
    def __init__(self,books):super().__init__(books);self.D=self.nw*64;self.books=books;lib()
    def raw(self,q):
        q=np.asarray(q);D=self.D;gg=D//2;hh=D//4
        if q.shape!=(D,) or not np.isin(q,[-2,-1,0,1,2]).all():raise ValueError('invalid tri query')
        x=pack(q<0);one=pack(np.abs(q)==1);two=pack(np.abs(q)==2);base=(C.c_int*3)(*(int(np.abs(a).sum()) for a in (q[:gg],q[gg:gg+hh],q[-hh:])));weighted=3 if one.any() and two.any() else 2 if two.any() else 1
        def ptr(a):return a.ctypes.data_as(C.POINTER(C.c_uint64))
        ids=(C.c_size_t*2)();hi=(C.c_int*2)();lo=(C.c_int*2)();counts=(C.c_size_t*2)();r=lib().packed_dual_top2(ptr(self.actor),ptr(self.patient),ptr(self.right),len(self.actor),len(self.patient),len(self.right),self.nw,ptr(x),ptr(one),ptr(two),base,weighted,ids,hi,lo,counts)
        if r:raise RuntimeError('invalid exact dual search')
        self.last_evaluated=tuple(map(int,counts));width=gg+hh;return tuple((self.decode(ids[i]) if hi[i]>=.5*width and hi[i]-lo[i]>=.15*width else None,hi[i],lo[i]) for i in (0,1))
    def qualified(self,q,raw=None):
        raw=self.raw(q) if raw is None else raw;gg=self.D//2;hh=self.D//4;out=[]
        for k,r in zip((0,1),raw):
            c,hi,lo=r
            if c is not None:
                bound=np.prod(np.stack([b[j] for b,j in zip(self.books,c)]),axis=0,dtype=np.int16);sl=slice(gg+k*hh,gg+(k+1)*hh)
                if int(bound[:gg]@q[:gg])<.5*gg or int(bound[sl]@q[sl])<.5*hh:c=None
            out.append(c)
        return tuple(out)
