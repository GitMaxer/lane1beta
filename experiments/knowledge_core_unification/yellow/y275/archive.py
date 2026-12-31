"""Lossless event-indexed native projected frames with exact physical time."""
from __future__ import annotations
from hashlib import sha256
import json,struct
import numpy as np
MAGIC=b'Y275v1\0'
MAX_TICKS=65536
MAX_META=65536

def meta_bytes(meta):
    if not isinstance(meta,dict) or not meta.get('owner') or not meta.get('source') or not meta.get('encoder'):raise ValueError('explicit owner, source and encoder')
    b=json.dumps(meta,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if len(b)>MAX_META:raise ValueError('metadata envelope')
    return b

def pack(v,winners,meta):
    a=np.asarray(v);w=np.asarray(winners)
    if a.ndim!=2 or a.shape[1]!=256 or not 1<=len(a)<=MAX_TICKS or a.dtype!=np.dtype('<f4') or not np.isfinite(a).all() or w.shape!=(len(a),) or w.dtype.kind not in 'iu' or np.any((w<0)|(w>128)):raise ValueError('native frame shape')
    a=np.ascontiguousarray(a,dtype='<f4');w=np.ascontiguousarray(w,dtype='u1')
    # Silent frames are omitted only when exact all-positive-zero bytes.
    if np.any(a[w==0].view('<u4')!=0):raise ValueError('silent frame not bitwise zero')
    mb=meta_bytes(meta);prefix=MAGIC+struct.pack('<II',len(a),len(mb))+mb+w.tobytes()+a[w>0].tobytes()
    dense=sha256(a.tobytes()).digest()
    return prefix+dense+sha256(prefix+dense).digest()

class Archive:
    def __init__(self,blob,expected_meta):
        if not isinstance(blob,bytes) or len(blob)<len(MAGIC)+8+64 or not blob.startswith(MAGIC):raise ValueError('format')
        if sha256(blob[:-32]).digest()!=blob[-32:]:raise ValueError('corruption')
        pos=len(MAGIC);n,m=struct.unpack_from('<II',blob,pos);pos+=8
        if not 1<=n<=MAX_TICKS or m>MAX_META or pos+m+n+64>len(blob):raise ValueError('length')
        if blob[pos:pos+m]!=meta_bytes(expected_meta):raise ValueError('owner/source/encoder mismatch')
        pos+=m;w=np.frombuffer(blob,dtype='u1',count=n,offset=pos);pos+=n
        count=int(np.count_nonzero(w))
        if np.any(w>128) or len(blob)!=pos+count*1024+64:raise ValueError('payload length')
        data=np.frombuffer(blob,dtype='<f4',count=count*256,offset=pos).reshape(count,256)
        if not np.isfinite(data).all():raise ValueError('nonfinite frame')
        self.winners=w;self.data=data;self.event_indices=np.cumsum(w>0,dtype=np.int32)-1
        self._densehash=blob[-64:-32]
        self.zero=np.frombuffer(bytes(1024),dtype='<f4')
    def at(self,index):
        if not isinstance(index,(int,np.integer)) or not 0<=index<len(self.winners):raise IndexError('physical tick')
        return self.zero if not self.winners[index] else self.data[self.event_indices[index]]
    def dense(self):
        a=np.zeros((len(self.winners),256),dtype='<f4');a[self.winners>0]=self.data
        if sha256(a.tobytes()).digest()!=self._densehash:raise ValueError('reconstructed frame digest mismatch')
        return a
