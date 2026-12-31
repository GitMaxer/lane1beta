"""Exact incremental top-two of disjoint factor rectangles."""
from dataclasses import dataclass
from hashlib import sha256
import ctypes as C
import weakref
import numpy as np
from ..purple_vsa2_streamed_factor_search_p200.search import Search as Base,lib,pack

def pin(deps):return sha256(repr(deps).encode()).hexdigest()
@dataclass(frozen=True)
class Top:
    index:tuple
    hi:int
    lo:int
@dataclass(frozen=True)
class Receipt:
    generation:str
    query_sha:str
    top:Top

class Search(Base):
    def __init__(self,books,prev=None):
        super().__init__(books);self.prev=prev;self._issued=weakref.WeakValueDictionary();self.pin=pin((tuple(self.actor.shape),tuple(self.patient.shape),self.right_sizes,*(sha256(a.tobytes()).hexdigest() for a in (self.actor,self.patient,self.right))))
        for a in (self.actor,self.patient,self.right):a.flags.writeable=False
        if prev is not None:
            if type(prev) is not Search or len(prev.actor)>=len(self.actor) or len(prev.patient)>=len(self.patient) or self.right_sizes!=prev.right_sizes or not np.array_equal(self.right,prev.right) or not np.array_equal(self.actor[:len(prev.actor)],prev.actor) or not np.array_equal(self.patient[:len(prev.patient)],prev.patient):raise ValueError('not monotone factor generation')
    def _query(self,q):
        q=np.asarray(q);D=len(q)
        if q.ndim!=1 or D!=self.nw*64 or not np.isin(q,[-2,-1,0,1,2]).all():raise ValueError('invalid query')
        b=np.ascontiguousarray(q.astype('<i2'));return b,sha256(b.tobytes()).hexdigest(),pack(q<0),pack(np.abs(q)==1),pack(np.abs(q)==2),int(np.abs(q).sum())
    def rect(self,a,b,qa,ao=0,bo=0):
        _,_,x,one,two,base=qa;weighted=3 if one.any() and two.any() else 2 if two.any() else 1
        def ptr(a):return a.ctypes.data_as(C.POINTER(C.c_uint64))
        winner=C.c_size_t();hi=C.c_int();lo=C.c_int();r=lib().packed_top2(ptr(a),ptr(b),ptr(self.right),len(a),len(b),len(self.right),self.nw,ptr(x),ptr(one),ptr(two),base,weighted,C.byref(winner),C.byref(hi),C.byref(lo))
        if r:raise RuntimeError('invalid native rectangle')
        j,r=divmod(winner.value,self.n);u,v=divmod(j,len(b));c,r=divmod(r,self.right_sizes[1]*self.right_sizes[2]);d,e=divmod(r,self.right_sizes[2]);return Top((u+ao,v+bo,c,d,e),hi.value,lo.value)
    def _mint(self,sha,top):
        r=Receipt(self.pin,sha,top);self._issued[id(r)]=r;return r
    def full(self,q):
        qa=self._query(q);return self._mint(qa[1],self.rect(self.actor,self.patient,qa))
    @staticmethod
    def merge(tops):
        first=min(tops,key=lambda t:(-t.hi,t.index));rest=[t.hi for t in tops if t is not first]+[t.lo for t in tops];return Top(first.index,first.hi,max(rest))
    def advance(self,q,receipt):
        qa=self._query(q)
        if self.prev is None or type(receipt) is not Receipt or receipt.generation!=self.prev.pin or receipt.query_sha!=qa[1] or self.prev._issued.get(id(receipt)) is not receipt:raise ValueError('wrong predecessor or source query')
        olda,oldb=len(self.prev.actor),len(self.prev.patient);one=self.rect(self.actor[olda:],self.patient,qa,ao=olda);two=self.rect(self.actor[:olda],self.patient[oldb:],qa,bo=oldb);return self._mint(qa[1],self.merge((receipt.top,one,two)))
    def result(self,r):
        if type(r) is not Receipt or r.generation!=self.pin or self._issued.get(id(r)) is not r:raise ValueError('stale result')
        a=r.top;D=self.nw*64;return a.index if a.hi>=.5*D and a.hi-a.lo>=.15*D else None
