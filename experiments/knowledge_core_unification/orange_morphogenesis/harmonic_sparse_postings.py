"""M407: exact address witness index beside the lossy HMT sketch.
40 canonical uint8 addresses/token remain authoritative. Optional prepared
postings are compact uint16 row IDs for <=65536 tokens, uint32 otherwise.
No semantic identity from overlap; token aliases remain distinct entries.
Snapshot is immutable, caller must supply independently current native
source-generation pin; no live encoder or runtime default modification.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ziwago.core import harmonic_microzones as h
def _hex(p):return type(p)is str and len(p)==64 and all(c in '0123456789abcdef'for c in p)
def _freeze(x):
    a=np.ascontiguousarray(x);return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)
def _digest(a):return sha256(str(a.dtype).encode()+b'\0'+str(a.shape).encode()+b'\0'+a.tobytes()).hexdigest()
@dataclass(frozen=True)
class SparseOverlapReceipt:
    index_pin:str
    source_generation:str
    query_pin:str
    token_ids:tuple
    scores:tuple
    execution_permitted:bool=False

class HarmonicSparsePostings:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable address index')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable address index')
        object.__delattr__(self,key)
    def __init__(self,table,*,source_generation):
        if type(table)is not h.NativeMicrozoneTable or table.geometry!=h.GEOMETRY_ID or not _hex(source_generation):raise ValueError('native source address table and generation')
        ids=tuple(table.token_ids);B=h._canonical_bins(table.bins)
        if not ids or len(ids)>1_000_000 or B.shape!=(len(ids),8,5)or len(set(ids))!=len(ids)or any(type(x)is not int or not 0<=x<2**63 for x in ids):raise ValueError('bounded unique token inventory')
        order=np.argsort(np.asarray(ids,dtype=np.int64));self._ids=_freeze(np.asarray(ids,dtype=np.int64)[order]);self._bins=_freeze(B[order])
        # Do not trust sketch equality as address identity.
        keys=(self._bins.astype(np.uint16)+np.arange(8,dtype=np.uint16)[None,:,None]*256).ravel()
        n=len(ids);dtype=np.uint16 if n<=65536 else np.uint32;row=np.repeat(np.arange(n,dtype=dtype),40)
        ix=np.argsort(keys,kind='stable');self._postings=_freeze(row[ix]);counts=np.bincount(keys,minlength=2048);self._offsets=_freeze(np.r_[0,np.cumsum(counts)].astype(np.uint32))
        self._source=source_generation;self._pin=sha256(repr(('hmt-postings-v1',source_generation,_digest(self._ids),_digest(self._bins),_digest(self._postings),_digest(self._offsets))).encode()).hexdigest();self._sealed=True
    def pin(self):return self._pin
    def bytes(self):return dict(addresses=self._bins.nbytes,ids=self._ids.nbytes,postings=self._postings.nbytes,offsets=self._offsets.nbytes)
    def _query(self,bins,expected_index,expected_source):
        if expected_index!=self._pin or expected_source!=self._source:raise ValueError('current exact address generation required')
        q=h._canonical_bins(bins)
        if q.shape!=(8,5):raise ValueError('single canonical address query')
        keys=(q.astype(np.uint16)+np.arange(8,dtype=np.uint16)[:,None]*256).ravel()
        return q,keys
    def scores(self,bins,*,expected_index,expected_source):
        q,keys=self._query(bins,expected_index,expected_source)
        rows=np.concatenate([self._postings[self._offsets[x]:self._offsets[x+1]]for x in keys]);v=np.bincount(rows.astype(np.int64,copy=False),minlength=len(self._ids))
        if v.max()>40:raise AssertionError('canonical overlap overflow')
        return v.astype(np.uint8)
    def topk(self,bins,k,*,expected_index,expected_source):
        q,_=self._query(bins,expected_index,expected_source)
        if type(k)is not int or not 1<=k<=len(self._ids):raise ValueError('valid top-k')
        scores=self.scores(q,expected_index=expected_index,expected_source=expected_source)
        threshold=np.partition(scores,len(scores)-k)[len(scores)-k];higher=np.flatnonzero(scores>threshold);equal=np.flatnonzero(scores==threshold);ii=np.concatenate((higher,equal[:k-len(higher)]));ii=ii[np.lexsort((self._ids[ii],-scores[ii].astype(np.int16)))]
        # Recheck returned candidate scores using direct source witnesses.
        if not np.array_equal(h.sparse_overlap(q,self._bins[ii]).sum(-1),scores[ii]):raise ValueError('postings/source mismatch')
        return SparseOverlapReceipt(self._pin,self._source,_digest(q),tuple(map(int,self._ids[ii])),tuple(map(int,scores[ii])))
    def verify(self,r,bins,*,expected_index,expected_source):
        if type(r)is not SparseOverlapReceipt or r.execution_permitted is not False or r.index_pin!=self._pin or r.source_generation!=self._source:return False
        try:return r==self.topk(bins,len(r.token_ids),expected_index=expected_index,expected_source=expected_source)
        except ValueError:return False
