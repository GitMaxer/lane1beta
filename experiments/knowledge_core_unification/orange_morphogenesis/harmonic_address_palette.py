"""M410: exact block-local dictionary archive for canonical HMT addresses.
Only 40-byte source address rows are authoritative; each block uses
dictionary bit-packed indices when smaller than raw. No float coordinates
are persisted. Cold restore requires trusted source generation, full
address digest and archive SHA; canonical format validated exactly.
No native runtime or semantic authority changes.
"""
from hashlib import sha256
from struct import Struct
import numpy as np
from ziwago.core import harmonic_microzones as h

_HEAD=Struct('<4sIB')
_BLOCK=Struct('<BIBI')
_MAGIC=b'HMP1'
_MAX=1_000_000
def _hex(p):return type(p)is str and len(p)==64 and all(c in '0123456789abcdef'for c in p)
def _freeze(a):
    x=np.ascontiguousarray(a);return np.frombuffer(x.tobytes(),dtype=x.dtype).reshape(x.shape)
def _address(ids,bins):
    return sha256(h.GEOMETRY_ID.encode()+np.asarray(ids,dtype='<u8').tobytes()+bins.tobytes()).hexdigest()
def _pack(ids,width):
    if width==0:return b''
    return np.packbits(((np.asarray(ids,dtype=np.uint32)[:,None]>>np.arange(width,dtype=np.uint32))&1).astype(np.uint8).ravel(),bitorder='little').tobytes()
def _read_codes(packed,width,rows):
    if width==0:return np.zeros(len(rows),dtype=np.int64)
    bit=np.asarray(rows,dtype=np.uint64)*width;base=(bit//8).astype(np.int64);shift=(bit%8).astype(np.uint32);buffer=np.frombuffer(packed+b'\0\0\0\0',dtype=np.uint8)
    word=np.zeros(len(rows),dtype=np.uint32)
    for k in range(4):word|=buffer[base+k].astype(np.uint32)<<(8*k)
    return ((word>>shift)&((1<<width)-1)).astype(np.int64)

class HarmonicAddressPalette:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable address palette')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable address palette')
        object.__delattr__(self,key)
    def __init__(self,table,*,source_generation):
        if type(table)is not h.NativeMicrozoneTable or table.geometry!=h.GEOMETRY_ID or not _hex(source_generation):raise ValueError('canonical native address table and source generation')
        ids=tuple(table.token_ids);B=h._canonical_bins(table.bins)
        if not ids or len(ids)>_MAX or B.shape!=(len(ids),8,5)or len(set(ids))!=len(ids)or any(type(x)is not int or not 0<=x<2**63 for x in ids):raise ValueError('bounded unique token IDs')
        order=np.argsort(np.asarray(ids,dtype=np.int64));self._init(np.asarray(ids,dtype=np.uint64)[order],B[order],source_generation)
    def _init(self,ids,B,source):
        n=len(ids);address=_address(ids,B);implicit=np.array_equal(ids,np.arange(n,dtype=np.uint64));parts=[_HEAD.pack(_MAGIC,n,0 if implicit else 1),bytes.fromhex(source),bytes.fromhex(address)]
        if not implicit:parts.append(np.asarray(ids,dtype='<u8').tobytes())
        blocks=[];stats=[]
        for m in range(8):
            raw=np.ascontiguousarray(B[:,m]);dictionary,index=np.unique(raw,axis=0,return_inverse=True);width=(len(dictionary)-1).bit_length();packed=_pack(index,width)
            if dictionary.nbytes+len(packed)<raw.nbytes:
                d=_freeze(dictionary);blocks.append((1,d,width,packed));parts.extend((_BLOCK.pack(1,len(d),width,len(packed)),d.tobytes(),packed));stats.append((1,len(d),width,len(packed)+d.nbytes))
            else:
                d=_freeze(raw);blocks.append((0,d,0,b''));parts.extend((_BLOCK.pack(0,n,0,raw.nbytes),d.tobytes()));stats.append((0,n,0,raw.nbytes))
        self._ids=_freeze(ids);self._blocks=tuple(blocks);self._source=source;self._address=address;self._blob=b''.join(parts);self._archive=sha256(self._blob).hexdigest();self._stats=tuple(stats);self._sealed=True
    def seal(self):return self._blob,self._archive,self._address
    def stats(self):return self._stats
    def read(self,rows,*,expected_archive,expected_source):
        if expected_archive!=self._archive or expected_source!=self._source:raise ValueError('current exact palette generation required')
        ix=np.asarray(rows)
        if ix.ndim!=1 or ix.dtype.kind not in 'iu' or np.any(ix<0)or np.any(ix>=len(self._ids)):raise ValueError('bounded row selection')
        ix=ix.astype(np.int64);B=np.empty((len(ix),8,5),dtype=np.uint8)
        for m,(mode,d,w,p)in enumerate(self._blocks):B[:,m]=d[_read_codes(p,w,ix)if mode else ix]
        return self._ids[ix],B
    def coordinates(self,*,dtype=np.float32,expected_archive,expected_source):
        if expected_archive!=self._archive or expected_source!=self._source:raise ValueError('current exact palette generation required')
        dt=np.dtype(dtype)
        if dt not in (np.dtype('float32'),np.dtype('float64')):raise ValueError('bounded coordinate precision')
        n=len(self._ids);out=np.empty((n,8,8),dtype=dt);ix=np.arange(n,dtype=np.int64)
        for m,(mode,d,w,p)in enumerate(self._blocks):
            # The same five-term sum as shared HMT encode, once/dictionary row.
            values=h._BASIS[d].sum(axis=-2).astype(dt)
            out[:,m]=values[_read_codes(p,w,ix)]if mode else values
        return out
    @classmethod
    def restore(cls,blob,*,expected_archive,expected_source,expected_address):
        if type(blob)is not bytes or len(blob)>64+_MAX*56+100 or not all(_hex(v)for v in (expected_archive,expected_source,expected_address))or sha256(blob).hexdigest()!=expected_archive:raise ValueError('trusted bounded archive identity')
        pos=0
        def pull(n):
            nonlocal pos
            if type(n)is not int or n<0 or pos+n>len(blob):raise ValueError('truncated archive')
            x=blob[pos:pos+n];pos+=n;return x
        magic,n,mode=_HEAD.unpack(pull(_HEAD.size))
        if magic!=_MAGIC or not 1<=n<=_MAX or mode not in(0,1):raise ValueError('invalid palette header')
        source=pull(32).hex();address=pull(32).hex()
        if source!=expected_source or address!=expected_address:raise ValueError('source/address authority mismatch')
        ids=np.arange(n,dtype=np.uint64)if mode==0 else np.frombuffer(pull(n*8),dtype='<u8')
        if np.any(ids>=2**63)or np.any(ids[1:]<=ids[:-1]):raise ValueError('canonical unique token order')
        B=np.empty((n,8,5),dtype=np.uint8)
        for m in range(8):
            kind,count,w,size=_BLOCK.unpack(pull(_BLOCK.size))
            if kind==0:
                if count!=n or w!=0 or size!=n*5:raise ValueError('invalid raw module')
                B[:,m]=np.frombuffer(pull(size),dtype=np.uint8).reshape(n,5)
            elif kind==1:
                if not 1<=count<=n or w!=(count-1).bit_length()or size!=(n*w+7)//8:raise ValueError('invalid packed module')
                d=np.frombuffer(pull(5*count),dtype=np.uint8).reshape(count,5);packed=pull(size);ix=_read_codes(packed,w,np.arange(n))
                if np.any(ix>=count):raise ValueError('palette code outside dictionary')
                B[:,m]=d[ix]
            else:raise ValueError('unknown module encoding')
        if pos!=len(blob)or not np.array_equal(B,h._canonical_bins(B))or _address(ids,B)!=expected_address:raise ValueError('canonical address payload differs')
        result=cls.__new__(cls);result._init(ids,B,source)
        if result._blob!=blob:raise ValueError('noncanonical palette archive')
        return result
