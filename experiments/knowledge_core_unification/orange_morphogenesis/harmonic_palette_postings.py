"""M411: exact overlap retrieval using compressed module dictionaries.
Postings reference unique module patterns, not every token copy. Prepared
codes are compact row IDs, so the hot index need not keep the serialized
archive or a fully expanded address matrix. All token IDs remain distinct;
source witnesses of selected candidates reconstructed and checked.
Immutable source/archived-address generation, no semantic identity claim.
"""
from hashlib import sha256
import numpy as np
from ziwago.core import harmonic_microzones as h
from .harmonic_address_palette import HarmonicAddressPalette,_read_codes
from .harmonic_sparse_postings import SparseOverlapReceipt,_freeze,_digest
class HarmonicPalettePostings:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable palette postings')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable palette postings')
        object.__delattr__(self,key)
    def __init__(self,palette,*,expected_archive,expected_address,expected_source):
        if type(palette)is not HarmonicAddressPalette or expected_archive!=palette._archive or expected_address!=palette._address or expected_source!=palette._source:raise ValueError('trusted current palette')
        self._ids=palette._ids;self._archive=expected_archive;self._source=expected_source;self._address=expected_address;n=len(self._ids);blocks=[]
        for mode,d,w,p in palette._blocks:
            dtype=np.uint16 if len(d)<=65536 else np.uint32
            codes=_freeze(_read_codes(p,w,np.arange(n)).astype(dtype))if mode else None
            keys=d.ravel();row=np.repeat(np.arange(len(d),dtype=dtype),5);ix=np.argsort(keys,kind='stable');post=_freeze(row[ix]);counts=np.bincount(keys,minlength=256);ends=_freeze(np.r_[0,np.cumsum(counts)].astype(np.uint32));blocks.append((d,codes,post,ends))
        self._blocks=tuple(blocks)
        self._pin=sha256(repr(('hmt-palette-postings-v1',expected_archive,expected_address,expected_source,_digest(self._ids),tuple(tuple(_digest(v)if v is not None else None for v in x)for x in blocks))).encode()).hexdigest();self._sealed=True
    def pin(self):return self._pin
    def bytes(self):
        return dict(ids=self._ids.nbytes,dictionaries=sum(x[0].nbytes for x in self._blocks),codes=sum(x[1].nbytes for x in self._blocks if x[1]is not None),postings=sum(x[2].nbytes for x in self._blocks),offsets=sum(x[3].nbytes for x in self._blocks))
    def _query(self,bins,expected_index,expected_source,expected_archive):
        if expected_index!=self._pin or expected_source!=self._source or expected_archive!=self._archive:raise ValueError('current exact palette index required')
        q=h._canonical_bins(bins)
        if q.shape!=(8,5):raise ValueError('single canonical address query')
        return q
    def scores(self,bins,*,expected_index,expected_source,expected_archive):
        q=self._query(bins,expected_index,expected_source,expected_archive);out=np.zeros(len(self._ids),dtype=np.uint8)
        for m,(d,c,post,off)in enumerate(self._blocks):
            rows=np.concatenate([post[off[x]:off[int(x)+1]]for x in q[m]])
            counts=np.bincount(rows.astype(np.int64,copy=False),minlength=len(d)).astype(np.uint8)
            out+=counts[c]if c is not None else counts
        return out
    def topk(self,bins,k,*,expected_index,expected_source,expected_archive):
        q=self._query(bins,expected_index,expected_source,expected_archive)
        if type(k)is not int or not 1<=k<=len(self._ids):raise ValueError('bounded top-k')
        scores=self.scores(q,expected_index=expected_index,expected_source=expected_source,expected_archive=expected_archive);cut=np.partition(scores,len(scores)-k)[len(scores)-k];higher=np.flatnonzero(scores>cut);eq=np.flatnonzero(scores==cut);ii=np.concatenate((higher,eq[:k-len(higher)]));ii=ii[np.lexsort((self._ids[ii],-scores[ii].astype(np.int16)))]
        B=np.stack([d[c[ii]if c is not None else ii]for d,c,_,_ in self._blocks],axis=1)
        if not np.array_equal(h.sparse_overlap(q,B).sum(-1),scores[ii]):raise ValueError('palette source witness mismatch')
        return SparseOverlapReceipt(self._pin,self._source,_digest(q),tuple(map(int,self._ids[ii])),tuple(map(int,scores[ii])))
    def verify(self,r,bins,*,expected_index,expected_source,expected_archive):
        if type(r)is not SparseOverlapReceipt or r.execution_permitted is not False or r.index_pin!=self._pin or r.source_generation!=self._source:return False
        try:return r==self.topk(bins,len(r.token_ids),expected_index=expected_index,expected_source=expected_source,expected_archive=expected_archive)
        except ValueError:return False
