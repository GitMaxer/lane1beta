"""Research-only lossless chunked binary raster with explicit observed masks."""
from __future__ import annotations
from hashlib import sha256
import struct
import zlib
import numpy as np

_HEADER=struct.Struct("<8sIIIIQI32s")
_MAGIC=b"L1SBv1\0\0"
_LENGTH=struct.Struct("<II")
_LIMIT=1<<27

def _validate(t,z,b,p,tick,chunk,anchor):
    if (not all(type(v) is int and v>0 for v in (t,z,b,p,chunk))
        or t>1<<20 or chunk>1<<16 or t*z*b*p>_LIMIT
        or type(tick) is not int or tick<0 or tick+t-1>=1<<64
        or not isinstance(anchor,bytes) or len(anchor)!=32):
        raise ValueError("unbounded raster geometry")

def _bitpack(a):
    return np.packbits(a.reshape(len(a),-1),axis=1,bitorder="little")

def _restore(a,width):
    if width%8 and np.any(a[:,-1]>>(width%8)):raise ValueError("invalid padding")
    return np.unpackbits(a,axis=1,count=width,bitorder="little").astype(bool)

def encode(events,observed,*,source_anchor,start_tick,chunk=32):
    if (not isinstance(events,np.ndarray) or events.ndim!=4 or events.dtype!=np.bool_
        or not isinstance(observed,np.ndarray) or observed.shape!=events.shape[:2] or observed.dtype!=np.bool_):
        raise ValueError("invalid binary raster")
    t,z,b,p=map(int,events.shape);_validate(t,z,b,p,start_tick,chunk,source_anchor)
    if np.any(events[~observed]):raise ValueError("unobserved event")
    packed=np.concatenate((_bitpack(observed),_bitpack(events)),axis=1)
    out=bytearray(_HEADER.pack(_MAGIC,t,z,b,p,start_tick,chunk,source_anchor))
    for k in range(0,t,chunk):
        block=packed[k:k+chunk].tobytes();comp=zlib.compress(block,level=6)
        payload=comp if len(comp)<len(block) else block
        out.extend(_LENGTH.pack(int(payload is comp),len(payload)));out.extend(payload)
    out.extend(sha256(out).digest());return bytes(out)

class SpikeBlockArchive:
    """Authenticate entire immutable packet once, then decode only selected blocks."""
    def __init__(self,blob,*,source_anchor,packet_sha256):
        if not isinstance(blob,bytes) or len(blob)<_HEADER.size+32:raise ValueError("invalid raster packet")
        if sha256(blob).hexdigest()!=packet_sha256 or sha256(memoryview(blob)[:-32]).digest()!=blob[-32:]:
            raise ValueError("packet authentication mismatch")
        magic,t,z,b,p,tick,chunk,anchor=_HEADER.unpack_from(blob)
        _validate(t,z,b,p,tick,chunk,source_anchor)
        if magic!=_MAGIC or anchor!=source_anchor:raise ValueError("source mismatch")
        self.shape=(t,z,b,p);self.tick=tick;self.chunk=chunk;self.blob=blob
        self.maskbytes=(z+7)//8;self.rowbytes=self.maskbytes+(z*b*p+7)//8
        pos=_HEADER.size;end=len(blob)-32;entries=[]
        for i in range(0,t,chunk):
            if pos+_LENGTH.size>end:raise ValueError("truncated block")
            mode,size=_LENGTH.unpack_from(blob,pos);pos+=_LENGTH.size
            n=min(chunk,t-i)*self.rowbytes
            if mode not in (0,1) or size<=0 or pos+size>end or (mode==0 and size!=n) or (mode==1 and size>=n):
                raise ValueError("invalid block length")
            entries.append((mode,pos,size,n));pos+=size
        if pos!=end:raise ValueError("trailing raster bytes")
        self.entries=tuple(entries)
    def read(self,start=0,end=None):
        t,z,b,p=self.shape;end=t if end is None else end
        if type(start) is not int or type(end) is not int or not 0<=start<end<=t:raise ValueError("invalid slice")
        out=[];obs=[];bytes_read=0
        for bi in range(start//self.chunk,(end-1)//self.chunk+1):
            mode,pos,size,n=self.entries[bi];payload=self.blob[pos:pos+size];bytes_read+=size
            if mode==1:
                d=zlib.decompressobj()
                try:r=d.decompress(payload,n+1)
                except zlib.error as e:raise ValueError("corrupt compressed raster") from e
                if len(r)!=n or not d.eof or d.unconsumed_tail or d.unused_data:raise ValueError("invalid compressed raster")
            else:r=payload
            a=np.frombuffer(r,dtype=np.uint8).reshape(-1,self.rowbytes)
            o=_restore(a[:,:self.maskbytes],z);v=_restore(a[:,self.maskbytes:],z*b*p).reshape(-1,z,b,p)
            if np.any(v[~o]):raise ValueError("unobserved decoded event")
            lo=max(0,start-bi*self.chunk);hi=min(len(a),end-bi*self.chunk)
            out.append(v[lo:hi]);obs.append(o[lo:hi])
        return np.concatenate(out),np.concatenate(obs),bytes_read
