"""Bounded deterministic encoding of a qualified numeric chart delta.
This codec binds a caller-provided authoritative source-state digest and
base content digest; it does not mint evidence or own source generations.
The caller must validate current source generation before using a record.
No pickle or dynamic code. Exact little-endian FP64 roundtrip.
"""
from hashlib import sha256
import struct
import numpy as np
from .reliable_chart_delta import ChartDelta,_basis,_pin

MAGIC=b'PCD1'
HEADER=struct.Struct('<4sHHH32s32s')
MAX_D=4096
MAX_R=256

def _digest(pin):
    if type(pin)is not str or len(pin)!=64 or any(c not in '0123456789abcdef' for c in pin):raise ValueError('canonical content digest required')
    return bytes.fromhex(pin)

def pack(delta,source_pin):
    if type(delta)is not ChartDelta:raise ValueError('typed chart delta')
    d,r,k=delta.w.shape[0],delta.a.shape[0],delta.rank
    if not 1<=r<=min(d,MAX_R) or not d<=MAX_D or not 0<=k<=r:raise ValueError('bounded chart record')
    head=HEADER.pack(MAGIC,d,r,k,_digest(delta.base_pin),_digest(source_pin))
    body=b''.join(np.asarray(z,dtype='<f8',order='C').tobytes() for z in (delta.a,delta.w,delta.c,delta.s))
    record=head+body
    return record+sha256(record).digest()

def unpack(record,*,expected_base,expected_source_pin):
    U=_basis(expected_base)
    if type(record)is not bytes or len(record)<HEADER.size+32:raise ValueError('bounded immutable record')
    magic,d,r,k,base_pin,source_pin=HEADER.unpack_from(record)
    if magic!=MAGIC or not 1<=r<=min(d,MAX_R) or not d<=MAX_D or not 0<=k<=r or U.shape!=(d,r):raise ValueError('chart record geometry')
    if len(record)!=HEADER.size+8*k*(r+d+2)+32:raise ValueError('chart record size')
    if base_pin!=_digest(_pin(U)) or source_pin!=_digest(expected_source_pin):raise ValueError('stale base/source generation')
    if sha256(record[:-32]).digest()!=record[-32:]:raise ValueError('corrupt record')
    z=np.frombuffer(record,dtype='<f8',offset=HEADER.size,count=k*(r+d+2))
    a=z[:r*k].reshape(r,k);w=z[r*k:(r+d)*k].reshape(d,k);c=z[(r+d)*k:(r+d+1)*k];s=z[(r+d+1)*k:]
    result=ChartDelta(a,w,c,s,base_pin.hex())
    result.pair(U) # Verify normals relative to authoritative base.
    return result
