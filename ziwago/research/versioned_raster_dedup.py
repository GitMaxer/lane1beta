"""Research-only exact immutable raster payload dedup; identity never inferred."""
from __future__ import annotations
from hashlib import sha256
import struct
import numpy as np
_META=struct.Struct("<IIII")
_HEX=frozenset("0123456789abcdef")
def _hash(v):
    if type(v) is not str or len(v)!=64 or not set(v)<=_HEX:raise ValueError("invalid digest")
    return bytes.fromhex(v)
def _pack(e,o):
    if not isinstance(e,np.ndarray) or e.dtype!=np.bool_ or e.ndim!=4 or not isinstance(o,np.ndarray) or o.dtype!=np.bool_ or o.shape!=e.shape[:2] or not all(0<n<1<<20 for n in e.shape) or e.size>1<<27 or e[~o].any():
        raise ValueError("invalid observed raster")
    return _META.pack(*e.shape)+np.packbits(o.reshape(-1),bitorder="little").tobytes()+np.packbits(e.reshape(-1),bitorder="little").tobytes()
def _unpack(p):
    t,z,b,n=_META.unpack_from(p);a=(t*z+7)//8;m=t*z*b*n
    o=np.unpackbits(np.frombuffer(p[_META.size:_META.size+a],dtype=np.uint8),count=t*z,bitorder="little").reshape(t,z).astype(bool)
    e=np.unpackbits(np.frombuffer(p[_META.size+a:],dtype=np.uint8),count=m,bitorder="little").reshape(t,z,b,n).astype(bool)
    return e,o
class VersionedRasterDedup:
    def __init__(self,max_bytes):
        if type(max_bytes) is not int or max_bytes<128:raise ValueError("invalid memory budget")
        self.max_bytes=max_bytes;self.payloads={};self.receipts={};self.used=set();self.payload_bytes=0;self.receipt_bytes=0
    @staticmethod
    def _receipt(owner,version,source,identity,tick,digest):
        o,v,s,i,p=map(_hash,(owner,version,source,identity,digest))
        if type(tick) is not int or not 0<=tick<1<<64:raise ValueError("invalid tick")
        return o+v+s+i+struct.pack("<Q",tick)+p
    def write(self,e,o,*,owner,version,source,identity,tick):
        payload=_pack(e,o);digest=sha256(payload).hexdigest();record=self._receipt(owner,version,source,identity,tick,digest);rid=sha256(record).hexdigest()
        source_key=(owner,version,source)
        if source_key in self.used:raise ValueError("duplicate source receipt")
        key=(owner,version,digest);old=self.payloads.get(key)
        if old is not None and old[0]!=payload:raise ValueError("content digest collision")
        extra=len(record)+96+(0 if old else len(payload))
        if self.payload_bytes+self.receipt_bytes+96*len(self.used)+extra>self.max_bytes:raise ValueError("budget refusal")
        self.receipts[rid]=(record,key);self.receipt_bytes+=len(record);self.used.add(source_key)
        if old:self.payloads[key]=(old[0],old[1]+1)
        else:self.payloads[key]=(payload,1);self.payload_bytes+=len(payload)
        return rid
    def _lookup(self,rid,owner,version,source,identity,tick):
        if rid not in self.receipts:raise ValueError("unknown receipt")
        record,key=self.receipts[rid];p,count=self.payloads[key]
        expect=self._receipt(owner,version,source,identity,tick,sha256(p).hexdigest())
        if record!=expect or key!=(owner,version,sha256(p).hexdigest()) or sha256(record).hexdigest()!=rid:raise ValueError("receipt binding mismatch")
        return record,key,p,count
    def read(self,rid,**binding):
        _,_,p,_=self._lookup(rid,**binding);return _unpack(p)
    def retract(self,rid,**binding):
        r,k,p,c=self._lookup(rid,**binding);del self.receipts[rid];self.receipt_bytes-=len(r)
        if c==1:del self.payloads[k];self.payload_bytes-=len(p)
        else:self.payloads[k]=(p,c-1)
    def report(self):
        independent=sum(len(self.payloads[k][0]) for _,k in self.receipts.values())
        return dict(receipts=len(self.receipts),unique_owner_version_payloads=len(self.payloads),payload_bytes=self.payload_bytes,receipt_bytes=self.receipt_bytes,independent_payload_bytes=independent,source_tombstone_bytes=96*len(self.used),logical_total_bytes=self.payload_bytes+self.receipt_bytes+96*len(self.used),independent_total_bytes=independent+self.receipt_bytes+96*len(self.used))
