"""M430 exact sparse weighted palette kernel and prepared positional query.
Optimizes M429 without changing source score, positions or top-k tie order.
Sparse vs dense choice uses count work only, never candidate relevance.
"""
from dataclasses import dataclass
import numpy as np
from .harmonic_sparse_postings import HarmonicSparsePostings,_digest,_freeze
from .harmonic_palette_postings import HarmonicPalettePostings
from .ordered_weighted_postings import count_field,WeightedReceipt
@dataclass(frozen=True)
class PreparedPosition:
    frame:np.ndarray
    field:np.ndarray
    frame_pin:str
    position:int

def prepare(frame,position):
    z,q=count_field(frame,position);return PreparedPosition(_freeze(z),_freeze(q),_digest(z),position)

def _check(index,query,expected_index,expected_source):
    if type(index)not in(HarmonicSparsePostings,HarmonicPalettePostings)or expected_index!=index.pin()or expected_source!=index._source or type(query)is not PreparedPosition:raise ValueError('current exact owner and prepared query required')
    # Prepared immutable bytes are validated once at construction; caller may
    # supply a manually constructed dataclass, so verify canonical witnessed
    # field before every public query. Kernel timing below includes this.
    if query.frame.flags.writeable or query.field.flags.writeable:raise ValueError('immutable query required')
    z,q=count_field(query.frame,query.position)
    if query.frame_pin!=_digest(z)or not np.array_equal(query.field,q):raise ValueError('prepared source witness mismatch')

def _weighted(post,off,field,n):
    keys=np.flatnonzero(field);sizes=(off[keys+1]-off[keys]).astype(np.int64);rows=np.concatenate([post[off[k]:off[k+1]]for k in keys]);weights=np.repeat(field[keys],sizes)
    return np.bincount(rows.astype(np.int64,copy=False),weights=weights,minlength=n).astype(np.uint16)

def _kernel(index,query,strategy):
    q=query.field;n=len(index._ids)
    if type(index)is HarmonicSparsePostings:return _weighted(index._postings,index._offsets,q.ravel(),n)
    if strategy not in ('dense','sparse','auto'):raise ValueError('known weighted palette strategy required')
    out=np.zeros(n,dtype=np.uint16)
    for m,(d,c,post,off)in enumerate(index._blocks):
        keys=np.flatnonzero(q[m]);work=int(np.sum(off[keys+1]-off[keys]));sparse=strategy=='sparse'or(strategy=='auto'and work<=5*len(d)//2)
        v=_weighted(post,off,q[m],len(d))if sparse else q[m,d].sum(-1,dtype=np.uint16);out+=v[c]if c is not None else v
    return out

def scores(index,query,*,expected_index,expected_source,strategy='auto'):
    _check(index,query,expected_index,expected_source);out=_kernel(index,query,strategy)
    if out.max()>40*len(query.frame):raise ValueError('weighted overflow')
    return out

def topk(index,query,k,*,expected_index,expected_source,strategy='auto'):
    s=scores(index,query,expected_index=expected_index,expected_source=expected_source,strategy=strategy)
    if type(k)is not int or not 1<=k<=len(s):raise ValueError('bounded k')
    cut=np.partition(s,len(s)-k)[len(s)-k];hi=np.flatnonzero(s>cut);eq=np.flatnonzero(s==cut);ii=np.concatenate((hi,eq[:k-len(hi)]));ii=ii[np.lexsort((index._ids[ii],-s[ii].astype(np.int32)))]
    B=index._bins[ii]if type(index)is HarmonicSparsePostings else np.stack([d[c[ii]if c is not None else ii]for d,c,_,_ in index._blocks],axis=1);w=sum(query.field[m,B[:,m,:]].sum(-1,dtype=np.uint16)for m in range(8))
    if not np.array_equal(w,s[ii]):raise ValueError('weighted source witness mismatch')
    return WeightedReceipt(index.pin(),expected_source,query.frame_pin,query.position,tuple(map(int,index._ids[ii])),tuple(map(int,s[ii])))

def verify(receipt,index,query,*,expected_index,expected_source,strategy='auto'):
    if type(receipt)is not WeightedReceipt or receipt.execution_permitted is not False:return False
    try:return receipt==topk(index,query,len(receipt.token_ids),expected_index=expected_index,expected_source=expected_source,strategy=strategy)
    except(ValueError,TypeError):return False
