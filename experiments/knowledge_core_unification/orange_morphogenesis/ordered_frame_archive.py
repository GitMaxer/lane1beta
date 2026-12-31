"""M435 exact compact ordered source frame references to current codebook.
This stores source references, not new semantic facts and not self-contained
without its pinned source owner. Native address bytes are revalidated on
read/rebind. A changed source never silently changes old knowledge.
"""
from dataclasses import dataclass
from hashlib import sha256
import struct
import numpy as np
from ziwago.core import harmonic_microzones as h
from .harmonic_sparse_postings import _freeze,_digest,_hex
MAGIC=b'HOF1';HEAD=struct.Struct('>4sH')
@dataclass(frozen=True)
class OrderedFrame:
    token_ids:tuple
    bins:np.ndarray
    frame_sha:str
    source_generation:str
    owner:str
    execution_permitted:bool=False

class OrderedFrameStore:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable ordered source owner')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable ordered source owner')
        object.__delattr__(self,key)
    def __init__(self,table,*,source_generation):
        if type(table)is not h.NativeMicrozoneTable or table.geometry!=h.GEOMETRY_ID or not _hex(source_generation):raise ValueError('exact source table and generation')
        ids=tuple(table.token_ids);b=h._canonical_bins(table.bins)
        if not ids or len(ids)>65536 or b.shape!=(len(ids),8,5)or len(set(ids))!=len(ids)or any(type(x)is not int or not 0<=x<2**63 for x in ids):raise ValueError('bounded unique source inventory')
        order=np.argsort(np.asarray(ids,dtype=np.int64));self.ids=_freeze(np.asarray(ids,dtype=np.int64)[order]);self.bins=_freeze(b[order]);self.source=source_generation;self.owner=sha256(('hof1:'+source_generation+':'+_digest(self.ids)+':'+_digest(self.bins)).encode()).hexdigest();self._sealed=True
    def _require(self,expected_source,expected_owner):
        if expected_source!=self.source or expected_owner!=self.owner:raise ValueError('current ordered source owner required')
    def encode(self,ids,*,expected_source,expected_owner):
        self._require(expected_source,expected_owner);ids=tuple(ids)
        if not 1<=len(ids)<=65535 or any(type(x)is not int or x<0 for x in ids):raise ValueError('bounded ordered token identities')
        a=np.asarray(ids,dtype=np.int64);row=np.searchsorted(self.ids,a)
        if np.any(row>=len(self.ids))or not np.array_equal(self.ids[row],a):raise ValueError('unresolved ordered source token')
        z=self.bins[row];body=HEAD.pack(MAGIC,len(ids))+bytes.fromhex(self.source)+bytes.fromhex(self.owner)+bytes.fromhex(_digest(z))+row.astype('<u2').tobytes();return body+sha256(body).digest()
    def decode(self,blob,*,expected_source,expected_owner):
        self._require(expected_source,expected_owner)
        if type(blob)is not bytes or len(blob)<HEAD.size+128+2:raise ValueError('bounded immutable ordered frame')
        body,check=blob[:-32],blob[-32:]
        if sha256(body).digest()!=check:raise ValueError('frame integrity')
        magic,n=HEAD.unpack_from(body)
        if magic!=MAGIC or n<1 or len(body)!=HEAD.size+96+2*n:raise ValueError('frame layout')
        pos=HEAD.size;source=body[pos:pos+32].hex();owner=body[pos+32:pos+64].hex();addr=body[pos+64:pos+96].hex();self._require(source,owner)
        rows=np.frombuffer(body[pos+96:],dtype='<u2').astype(np.int64)
        if np.any(rows>=len(self.ids)):raise ValueError('unknown source row')
        z=_freeze(self.bins[rows]);
        if addr!=_digest(z):raise ValueError('ordered source witness mismatch')
        return OrderedFrame(tuple(map(int,self.ids[rows])),z,check.hex(),source,owner)

def rebind(blob,old,new,*,expected_old_source,expected_old_owner,expected_new_source,expected_new_owner):
    if type(old)is not OrderedFrameStore or type(new)is not OrderedFrameStore:raise ValueError('exact old and new source owners required')
    r=old.decode(blob,expected_source=expected_old_source,expected_owner=expected_old_owner);out=new.encode(r.token_ids,expected_source=expected_new_source,expected_owner=expected_new_owner);p=new.decode(out,expected_source=expected_new_source,expected_owner=expected_new_owner)
    if not np.array_equal(r.bins,p.bins):raise ValueError('observed source geometry changed; requalification required')
    return out
