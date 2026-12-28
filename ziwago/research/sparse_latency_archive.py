"""Research-only first-spike code archive conditional on exact count presence."""
from __future__ import annotations
from hashlib import sha256
import struct
import numpy as np
import torch
from .exact_count_replay import ExactCountReplay
from .native_count_latency_archive import decode_latency
class SparseLatencyArchive:
    def __init__(self,counts,codes,n):
        if counts.shape!=codes.shape or not torch.equal(counts>0,codes>0):raise ValueError("inconsistent native presence")
        self.count=ExactCountReplay(counts,n);self.n=n;self.shape=tuple(codes.shape)
        decode_latency(codes,n)  # checks exact integer source
        q=(codes.double()*n).round().to(torch.int64);self.offsets=np.concatenate((np.array([0],dtype=np.uint64),np.cumsum((counts>0).sum(1).cpu().numpy(),dtype=np.uint64)));self.payload=q[counts>0].cpu().numpy().astype("u1" if n<=255 else "<u2").tobytes()
        self.source_sha256=sha256(codes.detach().cpu().contiguous().numpy().tobytes()).hexdigest();self.archive_sha256=self._digest()
    def _digest(self):
        return sha256(struct.pack("<III",*self.shape,self.n)+bytes.fromhex(self.count.archive_sha256)+bytes.fromhex(self.source_sha256)+self.offsets.astype("<u8").tobytes()+self.payload).hexdigest()
    def _slice(self,start,end):
        if self._digest()!=self.archive_sha256 or not 0<=start<end<=self.shape[0]:raise ValueError("latency archive binding mismatch")
        c,_=self.count.restore_slice(start,end,self.count.source_sha256,self.count.archive_sha256);present=c>0
        dt=np.dtype("u1" if self.n<=255 else "<u2");lo=int(self.offsets[start]);hi=int(self.offsets[end])
        q=np.frombuffer(self.payload[lo*dt.itemsize:hi*dt.itemsize],dtype=dt)
        if len(q)!=int(present.sum()) or (q==0).any() or (q>self.n).any():raise ValueError("invalid native latency payload")
        full=torch.zeros_like(c);full[present]=torch.from_numpy(q.astype(np.float32))/self.n
        return c,full
    def restore(self):
        c,full=self._slice(0,self.shape[0])
        if sha256(full.contiguous().numpy().tobytes()).hexdigest()!=self.source_sha256:raise ValueError("latency source mismatch")
        return c,decode_latency(full,self.n)
    def restore_slice(self,start,end):
        if type(start) is not int or type(end) is not int:raise ValueError("invalid slice")
        c,full=self._slice(start,end);return c,decode_latency(full,self.n)
    def report(self):
        return dict(count=self.count.report(),latency_payload_bytes=len(self.payload)+12+self.offsets.nbytes,payload_bytes=self.count.report()["packed_payload_bytes"]+len(self.payload)+12+self.offsets.nbytes,original_float_bytes=self.shape[0]*self.shape[1]*8,digest_bytes=128)
