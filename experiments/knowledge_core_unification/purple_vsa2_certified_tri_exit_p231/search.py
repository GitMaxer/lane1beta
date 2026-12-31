"""Certified optional second-path work with exact upper bound."""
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
        p=C.POINTER(C.c_uint64);s=C.c_size_t;i=C.c_int;ip=C.POINTER(i);_lib.packed_path_top2.argtypes=[p,p,p,s,s,s,s,p,p,p,ip,i,i,C.POINTER(s),ip,ip];_lib.packed_path_top2.restype=i
    return _lib
class Search(Base):
    def __init__(self,books):super().__init__(books);self.D=self.nw*64;self.books=books;lib()
    def _query(self,q):
        q=np.asarray(q);D=self.D
        if q.shape!=(D,) or not np.isin(q,[-2,-1,0,1,2]).all():raise ValueError('invalid tri query')
        x=pack(q<0);one=pack(np.abs(q)==1);two=pack(np.abs(q)==2);weighted=3 if one.any() and two.any() else 2 if two.any() else 1
        return x,one,two,weighted
    def scan(self,q,rail,qa):
        gg=self.D//2;hh=self.D//4;x,one,two,weighted=qa;sl=slice(gg+rail*hh,gg+(rail+1)*hh);base=(C.c_int*2)(int(np.abs(q[:gg]).sum()),int(np.abs(q[sl]).sum()))
        def ptr(a):return a.ctypes.data_as(C.POINTER(C.c_uint64))
        ids=(C.c_size_t*2)();hi=(C.c_int*2)();lo=(C.c_int*2)();r=lib().packed_path_top2(ptr(self.actor),ptr(self.patient),ptr(self.right),len(self.actor),len(self.patient),len(self.right),self.nw,ptr(x),ptr(one),ptr(two),base,weighted,rail,ids,hi,lo)
        if r:raise RuntimeError('invalid path scan')
        geo=(self.decode(ids[0]),hi[0],lo[0]);c=self.decode(ids[1]);top,second=hi[1],lo[1];width=gg+hh;b=None
        if top>=.5*width and top-second>=.15*width:
            b=np.prod(np.stack([z[j] for z,j in zip(self.books,c)]),axis=0,dtype=np.int16)
            if int(b[:gg]@q[:gg])<.5*gg or int(b[sl]@q[sl])<.5*hh:c=None
        else:c=None
        return c,geo,b
    def solve_certified(self,q):
        gg=self.D//2;hh=self.D//4;qa=self._query(q);a,geo,b=self.scan(q,0,qa);cert=False
        if a is not None:
            other=geo[2] if geo[0]==a else geo[1];upper=other+int(np.abs(q[-hh:]).sum());current=int(b[:gg]@q[:gg])+int(b[-hh:]@q[-hh:]);width=gg+hh
            # A different exact-path winner cannot achieve its margin against this
            # same candidate, regardless of how its unseen checksum bits align.
            if upper<.5*width or upper-current<.15*width:return a,True
        c,_,_=self.scan(q,1,qa);return (None if a is not None and c is not None and a!=c else a if a is not None else c),False
