"""M429 exact, source-bound weighted overlap of ordered HMT source frame.
Reuse prepared M407/M411 dictionaries. Query is a positional count field,
not a guessed five-bin sketch. Exact top-k verification and stale source
refusal; no native or semantic admission.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .harmonic_sparse_postings import HarmonicSparsePostings,_digest
from .harmonic_palette_postings import HarmonicPalettePostings
from .ordered_harmonic_binding import sparse_bundle,shift
from ziwago.core import harmonic_microzones as h

@dataclass(frozen=True)
class WeightedReceipt:
    index_pin:str
    source_generation:str
    frame_pin:str
    position:int
    token_ids:tuple
    scores:tuple
    execution_permitted:bool=False

def count_field(frame,position):
    z=h._canonical_bins(frame)
    if z.ndim!=3 or not 1<=len(z)<256 or type(position)is not int or not 0<=position<len(z):raise ValueError('explicit ordered source frame and position')
    f=sparse_bundle(z);q=np.stack([np.roll(f[m],-int(shift(position)[m]))for m in range(8)]).astype(np.uint16)
    if not np.all(q.sum(-1)==5*len(z)):raise AssertionError('source count mismatch')
    return z,q

def _position(index,frame,position,expected_index,expected_source):
    if type(index)not in (HarmonicSparsePostings,HarmonicPalettePostings)or expected_index!=index.pin()or expected_source!=index._source:raise ValueError('current exact source index required')
    return count_field(frame,position)

def scores(index,frame,position,*,expected_index,expected_source):
    z,q=_position(index,frame,position,expected_index,expected_source);n=len(index._ids)
    if type(index)is HarmonicPalettePostings:
        out=np.zeros(n,dtype=np.uint16)
        for m,(d,c,_,_)in enumerate(index._blocks):
            v=q[m,d].sum(-1,dtype=np.uint16);out+=v[c]if c is not None else v
    else:
        v=q.ravel();keys=np.flatnonzero(v);rows=[];weights=[]
        for k in keys:
            r=index._postings[index._offsets[k]:index._offsets[k+1]];rows.append(r);weights.append(np.full(len(r),v[k],dtype=np.uint16))
        out=np.bincount(np.concatenate(rows).astype(np.int64),weights=np.concatenate(weights),minlength=n).astype(np.uint16)
    if out.max()>40*len(z):raise ValueError('weighted source score out of bounds')
    return out

def topk(index,frame,position,k,*,expected_index,expected_source):
    z,q=_position(index,frame,position,expected_index,expected_source)
    if type(k)is not int or not 1<=k<=len(index._ids):raise ValueError('bounded top-k')
    s=scores(index,z,position,expected_index=expected_index,expected_source=expected_source);cut=np.partition(s,len(s)-k)[len(s)-k];hi=np.flatnonzero(s>cut);eq=np.flatnonzero(s==cut);ii=np.concatenate((hi,eq[:k-len(hi)]));ii=ii[np.lexsort((index._ids[ii],-s[ii].astype(np.int32)))]
    B=index._bins[ii]if type(index)is HarmonicSparsePostings else np.stack([d[c[ii]if c is not None else ii]for d,c,_,_ in index._blocks],axis=1)
    witness=sum(q[m,B[:,m,:]].sum(-1,dtype=np.uint16)for m in range(8))
    if not np.array_equal(witness,s[ii]):raise ValueError('weighted posting/source witness mismatch')
    return WeightedReceipt(index.pin(),expected_source,_digest(z),position,tuple(map(int,index._ids[ii])),tuple(map(int,s[ii])))

def verify(receipt,index,frame,*,expected_index,expected_source):
    if type(receipt)is not WeightedReceipt or receipt.execution_permitted is not False:return False
    try:return receipt==topk(index,frame,receipt.position,len(receipt.token_ids),expected_index=expected_index,expected_source=expected_source)
    except (ValueError,TypeError):return False
