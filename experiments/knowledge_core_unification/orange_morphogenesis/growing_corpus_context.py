"""M161 detached observed lexical microzone expansion.
A new target row is learned from actual new source cooccurrences with
the old pinned context basis. Old M/keys/weights stay exactly unchanged.
Old and newly observed native64 cue keys compete at read; no word ID
input. New source rows are separate reversible integer deltas.
"""
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
import numpy as np
from scipy import sparse
from .corpus_context_bank import ContextBank,_digest_array,project_rows

def count_pin(matrix):
    m=matrix.copy();m.sum_duplicates();m.eliminate_zeros();m.sort_indices()
    return sha256((_digest_array(m.data)+_digest_array(m.indices)+_digest_array(m.indptr)+repr(m.shape)).encode()).hexdigest()

@dataclass(frozen=True)
class NewSource:
    source:str
    raw_pin:str
    counts:object
    pin:str
    @classmethod
    def observed(cls,source,raw_pin,counts):
        if not isinstance(source,str) or not source or not isinstance(raw_pin,str) or len(raw_pin)!=64 or not sparse.isspmatrix_csr(counts):raise ValueError('observed new source')
        m=counts.copy();m.sum_duplicates();m.eliminate_zeros();m.sort_indices()
        if m.dtype.kind not in 'iu' or np.any(m.data<=0):raise ValueError('positive integral witnessed contexts')
        return cls(source,raw_pin,m,count_pin(m))

@dataclass(frozen=True)
class GrowthReceipt:
    pin:str
    cue_pin:str
    row:int
    base_receipt:object
    proof:tuple
    field_pin:str

class GrowthBank:
    def __init__(self,base,new_keys,sources,*,min_sources=3,min_cos=.9999,min_margin=1e-5):
        if type(base)is not ContextBank:raise ValueError('current corpus authority')
        self.base=base;self._base_pin=base.pin();self._lock=RLock();self._new=np.array(new_keys,dtype=np.float64,copy=True);self.n=len(self._new)
        if self._new.shape!=(self.n,64) or self.n==0 or not np.isfinite(self._new).all() or np.any(np.linalg.norm(self._new,axis=1)<1e-12):raise ValueError('new finite cue observations')
        self._new/=np.linalg.norm(self._new,axis=1,keepdims=True)
        if min_sources<1 or not -1<=min_cos<=1 or not 0<min_margin<=2:raise ValueError('bounded policy')
        self._cos=min_cos;self._margin=min_margin;self._min_sources=min_sources
        self._sources={};self._proof=[set() for _ in range(self.n)];self._retired=set();self._generation=0;counts=sparse.csr_matrix((self.n,base.n),dtype=np.int64)
        for packet in sources:
            self._validate(packet)
            if packet.source in self._sources:raise ValueError('distinct observed source')
            m=packet.counts.copy();self._sources[packet.source]=NewSource(packet.source,packet.raw_pin,m,packet.pin);counts+=m
            for i in np.flatnonzero(np.diff(m.indptr)):self._proof[i].add(packet.source)
        self._counts=counts;self._fields=project_rows(counts,base._prior,base._projection,base._shift);self._keys=np.concatenate((base._keys,self._new));self._keys.setflags(write=False);self._geometry=sha256((_digest_array(self._keys)+repr((min_sources,min_cos,min_margin))).encode()).hexdigest();self._pin=self._make_pin()
    def _validate(self,p):
        if type(p)is not NewSource or type(p.source)is not str or not p.source or type(p.raw_pin)is not str or len(p.raw_pin)!=64 or not sparse.isspmatrix_csr(p.counts) or p.counts.shape!=(self.n,self.base.n) or p.counts.dtype.kind not in 'iu' or np.any(p.counts.data<=0) or p.pin!=count_pin(p.counts):raise ValueError('new observed source integrity')
    def _make_pin(self):return sha256(repr((self._base_pin,self._geometry,self._generation,sorted((s,p.raw_pin,p.pin) for s,p in self._sources.items()),sorted(self._retired))).encode()).hexdigest()
    def pin(self):
        with self._lock:return self._pin
    def _current(self,p):return p==self._pin and self.base.pin()==self._base_pin
    def admit(self,cue,*,expected_pin):
        with self._lock:
            if not self._current(expected_pin):return None
            a=self.base._cue(cue)
            if a is None:return None
            r=self._keys@a;top=np.argpartition(r,-2)[-2:];idx=int(top[np.argmax(r[top])])
            if r[idx]<self._cos or r[idx]-float(np.min(r[top]))<self._margin:return None
            cp=_digest_array(a)
            if idx<self.base.n:
                z=self.base.admit_prepared(cue,expected_pin=self._base_pin)
                if z is None or z.row!=idx:return None
                return GrowthReceipt(self._pin,cp,idx,z,z.sources,z.field_pin)
            j=idx-self.base.n
            if len(self._proof[j])<self._min_sources or not np.linalg.norm(self._fields[j])>1e-12:return None
            proof=tuple(sorted((s,self._sources[s].raw_pin,self._sources[s].pin) for s in self._proof[j]))
            return GrowthReceipt(self._pin,cp,idx,None,proof,_digest_array(self._fields[j]))
    def resolve(self,r,cue,*,expected_pin):
        with self._lock:
            q=self.admit(cue,expected_pin=expected_pin)
            if q is None or type(r)is not GrowthReceipt or q!=r:return None
            if q.base_receipt is not None:return self.base.resolve_prefix_prepared(q.base_receipt,cue,self.base.projection_width(),expected_pin=self._base_pin)
            return self._fields[q.row-self.base.n].copy()
    def revoke(self,source,*,expected_pin):
        with self._lock:
            if not self._current(expected_pin) or source not in self._sources:raise ValueError('current new source required')
            p=self._sources[source];m=p.counts;affected=np.flatnonzero(np.diff(m.indptr));counts=self._counts-m;counts.eliminate_zeros()
            if np.any(counts.data<0) or any(source not in self._proof[i] for i in affected):raise ValueError('invalid source delta')
            fields=project_rows(counts[affected],self.base._prior,self.base._projection,self.base._shift);self._counts=counts;self._fields[affected]=fields
            for i in affected:self._proof[i].remove(source)
            del self._sources[source];self._retired.add(source);self._generation+=1;self._pin=self._make_pin();return self._pin
    def diagnostic_new(self):
        with self._lock:return count_pin(self._counts),_digest_array(self._fields),sha256(repr(tuple(tuple(sorted((s,self._sources[s].raw_pin,self._sources[s].pin) for s in v)) for v in self._proof)).encode()).hexdigest()
