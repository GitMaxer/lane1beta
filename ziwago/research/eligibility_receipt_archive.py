"""Authenticated portable CSR surviving-affine receipts with shared clock table."""
from __future__ import annotations
import hashlib,struct
import numpy as np
import torch
from .chunked_eligibility_receipt import ChunkedEligibilityReceipt
MAGIC=b"LANEEL01"
HEADER=struct.Struct("<8sIIIIIdQQ32s")
def _binding(value):
    if not isinstance(value,str) or len(value)!=64:raise ValueError("invalid owner binding")
    try:return bytes.fromhex(value)
    except ValueError:raise ValueError("invalid owner binding") from None
def _index_type(n):
    return "<u1" if n<=256 else "<u2" if n<=65536 else "<u4"
def pack(r,binding):
    md=_binding(binding);w=r.width;n=len(r.columns)
    if w>=2**32 or n>=2**32 or r.steps>=2**32:raise ValueError("receipt exceeds archive bounds")
    order=torch.argsort(r.columns,stable=True);cols=r.columns[order].numpy();times=r.times[order].numpy();values=r.values[order].numpy()
    if not np.isfinite(times).all() or not np.isfinite(values).all() or np.any(times>0) or np.any(times<r.clock) or np.any(cols<0) or np.any(cols>=w):raise ValueError("invalid receipt events")
    clocks,codes=np.unique(times,return_inverse=True)
    offsets=np.concatenate(([0],np.cumsum(np.bincount(cols,minlength=w)))).astype("<u4")
    reset=np.packbits(r.reset.numpy(),bitorder="little")
    body=offsets.tobytes()+reset.tobytes()+clocks.astype("<f8").tobytes()+codes.astype(_index_type(len(clocks))).tobytes()+values.astype("<f8").tobytes()
    return HEADER.pack(MAGIC,w,n,len(clocks),r.steps,len(reset),r.clock,r.additions,r.resets,md)+body
def restore(blob,binding,expected_sha256):
    if type(blob) is not bytes or hashlib.sha256(blob).hexdigest()!=expected_sha256 or len(blob)<HEADER.size:raise ValueError("receipt digest mismatch")
    magic,w,n,k,steps,rs,clock,additions,resets,md=HEADER.unpack_from(blob)
    if magic!=MAGIC or md!=_binding(binding) or not w or rs!=(w+7)//8 or k>n or (n and not k) or n>additions or k>steps or not np.isfinite(clock) or clock>0:raise ValueError("receipt binding/shape mismatch")
    dt=_index_type(k);idx_bytes=np.dtype(dt).itemsize
    if len(blob)!=HEADER.size+4*(w+1)+rs+8*k+idx_bytes*n+8*n:raise ValueError("receipt length mismatch")
    p=HEADER.size
    offsets=np.frombuffer(blob,dtype="<u4",count=w+1,offset=p).astype(np.int64);p+=4*(w+1)
    if offsets[0]!=0 or offsets[-1]!=n or np.any(np.diff(offsets)<0):raise ValueError("invalid receipt offsets")
    reset=np.unpackbits(np.frombuffer(blob,dtype=np.uint8,count=rs,offset=p),bitorder="little");p+=rs
    if np.any(reset[w:]):raise ValueError("invalid reset padding")
    clocks=np.frombuffer(blob,dtype="<f8",count=k,offset=p);p+=8*k
    if not np.isfinite(clocks).all() or np.any(np.diff(clocks)<=0) or np.any(clocks<clock) or np.any(clocks>0):raise ValueError("invalid shared clock table")
    codes=np.frombuffer(blob,dtype=dt,count=n,offset=p).astype(np.int64);p+=idx_bytes*n
    values=np.frombuffer(blob,dtype="<f8",count=n,offset=p).copy()
    if np.any(codes>=k) or not np.isfinite(values).all():raise ValueError("invalid receipt entries")
    r=ChunkedEligibilityReceipt(w);r.clock=clock;r.steps=steps;r.additions=additions;r.resets=resets
    r.reset=torch.from_numpy(reset[:w].astype(np.bool_));r.columns=torch.from_numpy(np.repeat(np.arange(w,dtype=np.int64),np.diff(offsets)));r.times=torch.from_numpy(clocks[codes].copy());r.values=torch.from_numpy(values)
    return r
