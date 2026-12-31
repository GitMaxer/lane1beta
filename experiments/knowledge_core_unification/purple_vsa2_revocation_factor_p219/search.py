"""Selective exact numerical top-two invalidation; in-process minted receipts."""
from dataclasses import dataclass
from hashlib import sha256
import ctypes as C,weakref,subprocess,tempfile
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
        p=C.POINTER(C.c_uint64);s=C.c_size_t;i=C.c_int;_lib.packed_top2.argtypes=[p,p,p,s,s,s,s,p,p,p,i,i,C.POINTER(s),C.POINTER(s),C.POINTER(i),C.POINTER(i)];_lib.packed_top2.restype=i
    return _lib
@dataclass(frozen=True)
class Top:
    winner:tuple
    runner:tuple
    hi:int
    lo:int
@dataclass(frozen=True)
class Receipt:
    generation:str
    query_sha:str
    top:Top

class Search:
    def __init__(self,books=None,*,prev=None,removed=()):
        self.prev=prev;self._issued=weakref.WeakValueDictionary();
        if prev is None:
            if books is None or removed:raise ValueError('initial codebook')
            b=Base(books);self.actor=b.actor;self.patient=b.patient;self.right=b.right;self.right_sizes=b.right_sizes;self.n=b.n;self.nw=b.nw;self.live_a=tuple(range(len(self.actor)));self.live_b=tuple(range(len(self.patient)));self.base=sha256(repr((self.actor.shape,self.patient.shape,self.right.shape,self.right_sizes)).encode()+b''.join(a.tobytes() for a in (self.actor,self.patient,self.right))).hexdigest()
            for a in (self.actor,self.patient,self.right):a.flags.writeable=False
        else:
            if books is not None or not removed or any(type(i) is not int or i not in prev.live_a or i not in prev.live_b for i in removed) or len(set(removed))!=len(removed):raise ValueError('monotone revocation only')
            self.actor,self.patient,self.right,self.right_sizes,self.n,self.nw,self.base=prev.actor,prev.patient,prev.right,prev.right_sizes,prev.n,prev.nw,prev.base;self.live_a=tuple(i for i in prev.live_a if i not in removed);self.live_b=tuple(i for i in prev.live_b if i not in removed)
        self.A=np.ascontiguousarray(self.actor[list(self.live_a)]);self.B=np.ascontiguousarray(self.patient[list(self.live_b)]);self.A.flags.writeable=False;self.B.flags.writeable=False;self.pin=sha256(repr((self.base,self.live_a,self.live_b)).encode()).hexdigest();lib()
    def _query(self,q):
        q=np.asarray(q);D=len(q)
        if q.ndim!=1 or D!=self.nw*64 or not np.isin(q,[-2,-1,0,1,2]).all():raise ValueError('invalid query')
        b=np.ascontiguousarray(q.astype('<i2'));return sha256(b.tobytes()).hexdigest(),pack(q<0),pack(np.abs(q)==1),pack(np.abs(q)==2),int(np.abs(q).sum())
    def _mint(self,sha,top):
        r=Receipt(self.pin,sha,top);self._issued[id(r)]=r;return r
    def _decode(self,index):
        j,r=divmod(index,self.n);a,b=divmod(j,len(self.B));c,r=divmod(r,self.right_sizes[1]*self.right_sizes[2]);d,e=divmod(r,self.right_sizes[2]);return self.live_a[a],self.live_b[b],c,d,e
    def _full(self,qa):
        sha,q,one,two,base=qa;weighted=3 if one.any() and two.any() else 2 if two.any() else 1
        def ptr(a):return a.ctypes.data_as(C.POINTER(C.c_uint64))
        i=C.c_size_t();j=C.c_size_t();hi=C.c_int();lo=C.c_int();r=lib().packed_top2(ptr(self.A),ptr(self.B),ptr(self.right),len(self.A),len(self.B),len(self.right),self.nw,ptr(q),ptr(one),ptr(two),base,weighted,C.byref(i),C.byref(j),C.byref(hi),C.byref(lo))
        if r:raise RuntimeError('invalid native search')
        return self._mint(sha,Top(self._decode(i.value),self._decode(j.value),hi.value,lo.value))
    def full(self,q):return self._full(self._query(q))
    def refresh(self,q,receipt):
        qa=self._query(q)
        if self.prev is None or type(receipt) is not Receipt or receipt.generation!=self.prev.pin or receipt.query_sha!=qa[0] or self.prev._issued.get(id(receipt)) is not receipt:raise ValueError('wrong predecessor or source query')
        t=receipt.top;valid=all(k[0] in self.live_a and k[1] in self.live_b for k in (t.winner,t.runner));return (self._mint(qa[0],t),False) if valid else (self._full(qa),True)
    def result(self,r):
        if type(r) is not Receipt or r.generation!=self.pin or self._issued.get(id(r)) is not r:raise ValueError('stale result')
        t=r.top;D=self.nw*64;return t.winner if t.hi>=.5*D and t.hi-t.lo>=.15*D else None
