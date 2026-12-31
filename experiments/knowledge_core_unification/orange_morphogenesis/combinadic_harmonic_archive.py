"""M412: exact 34-bit colex ranks for canonical 5-of-256 address sets.
Optional v2 cold envelope over the M410 palette address identity. Each
block independently chooses packed combinadic rows or a rank dictionary
plus packed indices. Exact existing M410 owner reconstructed on restore;
no approximate HMT sketch is used as address evidence.
"""
from hashlib import sha256
from math import comb
from struct import Struct
import numpy as np
from .harmonic_address_palette import HarmonicAddressPalette,_address,_hex,_pack,_read_codes
from ziwago.core import harmonic_microzones as h

_HEAD=Struct('<4sIB')
_BLOCK=Struct('<BIBI')
_MAGIC=b'HMC2'
_MAX=1_000_000
_FIVE=comb(256,5)
_WIDTH=(_FIVE-1).bit_length()
_C=np.asarray([[comb(x,k)if x>=k else 0 for x in range(256)]for k in range(1,6)],dtype=np.uint64)
def rank_sets(rows):
    a=np.asarray(rows)
    if a.ndim!=2 or a.shape[1]!=5 or a.dtype.kind not in 'iu' or np.any(a<0)or np.any(a>=256)or np.any(a[:,1:]<=a[:,:-1]):raise ValueError('canonical five sorted unique addresses')
    return np.sum(_C[np.arange(5)[None,:],a],axis=1,dtype=np.uint64)
def unrank_sets(rank):
    r=np.asarray(rank)
    if r.ndim!=1 or r.dtype.kind not in 'iu'or np.any(r<0)or np.any(r>=_FIVE):raise ValueError('bounded combinadic rank')
    rest=r.astype(np.uint64,copy=True);out=np.empty((len(r),5),dtype=np.uint8)
    for k in range(4,-1,-1):
        a=np.searchsorted(_C[k],rest,side='right')-1;out[:,k]=a;rest-=_C[k,a]
    if np.any(rest)or np.any(out[:,1:]<=out[:,:-1]):raise ValueError('invalid combinadic rank')
    return out
def _pack_rank(rows):
    v=rank_sets(rows);bits=((v[:,None]>>np.arange(_WIDTH,dtype=np.uint64))&1).astype(np.uint8)
    return np.packbits(bits.ravel(),bitorder='little').tobytes()
def _unpack_rank(payload,n):
    if len(payload)!=(n*_WIDTH+7)//8:raise ValueError('rank payload length')
    bits=np.unpackbits(np.frombuffer(payload,dtype=np.uint8),bitorder='little',count=n*_WIDTH).reshape(n,_WIDTH)
    ranks=np.sum(bits.astype(np.uint64)<<np.arange(_WIDTH,dtype=np.uint64),axis=1,dtype=np.uint64)
    out=unrank_sets(ranks)
    if _pack_rank(out)!=payload:raise ValueError('noncanonical rank padding')
    return out
def seal(palette,*,expected_archive,expected_address,expected_source):
    if type(palette)is not HarmonicAddressPalette or palette._archive!=expected_archive or palette._address!=expected_address or palette._source!=expected_source:raise ValueError('trusted palette address identity')
    n=len(palette._ids);ids,B=palette.read(np.arange(n),expected_archive=expected_archive,expected_source=expected_source);implicit=np.array_equal(ids,np.arange(n,dtype=np.uint64))
    parts=[_HEAD.pack(_MAGIC,n,0 if implicit else 1),bytes.fromhex(expected_source),bytes.fromhex(expected_address)]
    if not implicit:parts.append(np.asarray(ids,dtype='<u8').tobytes())
    stats=[]
    for m in range(8):
        raw=B[:,m];direct=_pack_rank(raw);d,index=np.unique(raw,axis=0,return_inverse=True);w=(len(d)-1).bit_length();packed=_pack(index,w);ranked=_pack_rank(d)
        if len(ranked)+len(packed)<len(direct):
            parts.extend((_BLOCK.pack(1,len(d),w,len(packed)),ranked,packed));stats.append((1,len(d),w,len(ranked)+len(packed)))
        else:
            parts.extend((_BLOCK.pack(0,n,0,0),direct));stats.append((0,n,0,len(direct)))
    blob=b''.join(parts);return blob,sha256(blob).hexdigest(),tuple(stats)
def restore(blob,*,expected_archive,expected_source,expected_address):
    if type(blob)is not bytes or len(blob)>64+_MAX*56+100 or not all(_hex(v)for v in (expected_archive,expected_source,expected_address))or sha256(blob).hexdigest()!=expected_archive:raise ValueError('trusted archive identity')
    pos=0
    def pull(n):
        nonlocal pos
        if type(n)is not int or n<0 or pos+n>len(blob):raise ValueError('truncated archive')
        v=blob[pos:pos+n];pos+=n;return v
    magic,n,mode=_HEAD.unpack(pull(_HEAD.size))
    if magic!=_MAGIC or not 1<=n<=_MAX or mode not in(0,1):raise ValueError('invalid combinadic header')
    source=pull(32).hex();address=pull(32).hex()
    if source!=expected_source or address!=expected_address:raise ValueError('source address authority mismatch')
    ids=np.arange(n,dtype=np.uint64)if mode==0 else np.frombuffer(pull(n*8),dtype='<u8')
    if np.any(ids>=2**63)or np.any(ids[1:]<=ids[:-1]):raise ValueError('canonical token ID order')
    B=np.empty((n,8,5),dtype=np.uint8)
    for m in range(8):
        kind,count,w,size=_BLOCK.unpack(pull(_BLOCK.size))
        if kind==0:
            if count!=n or w!=0 or size!=0:raise ValueError('invalid raw rank module')
            B[:,m]=_unpack_rank(pull((n*_WIDTH+7)//8),n)
        elif kind==1:
            if not 1<=count<=n or w!=(count-1).bit_length()or size!=(n*w+7)//8:raise ValueError('invalid rank dictionary')
            d=_unpack_rank(pull((count*_WIDTH+7)//8),count);p=pull(size);ix=_read_codes(p,w,np.arange(n))
            if np.any(ix>=count):raise ValueError('dictionary code out of bounds')
            B[:,m]=d[ix]
        else:raise ValueError('unknown block format')
    if pos!=len(blob)or _address(ids,B)!=expected_address:raise ValueError('exact source address payload mismatch')
    result=HarmonicAddressPalette.__new__(HarmonicAddressPalette);result._init(ids,B,source);v,vpin,_=result.seal();again,_,_=seal(result,expected_archive=vpin,expected_address=expected_address,expected_source=source)
    if again!=blob:raise ValueError('noncanonical combinadic envelope')
    return result
