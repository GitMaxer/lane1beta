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
        q=(codes.double()*n).round().to(torch.int64);self.payload=q[counts>0].cpu().numpy().astype("u1" if n<=255 else "<u2").tobytes()
        self.source_sha256=sha256(codes.detach().cpu().contiguous().numpy().tobytes()).hexdigest();self.archive_sha256=self._digest()
    def _digest(self):
        return sha256(struct.pack("<III",*self.shape,self.n)+bytes.fromhex(self.count.archive_sha256)+bytes.fromhex(self.source_sha256)+self.payload).hexdigest()
    def restore(self):
        if self._digest()!=self.archive_sha256:raise ValueError("latency archive binding mismatch")
        c=self.count.restore(self.count.source_sha256,self.count.archive_sha256);present=c>0
        q=np.frombuffer(self.payload,dtype="u1" if self.n<=255 else "<u2")
        if len(q)!=int(present.sum()) or (q==0).any() or (q>self.n).any():raise ValueError("invalid native latency payload")
        full=torch.zeros_like(c);full[present]=torch.from_numpy(q.astype(np.float32))/self.n
        if sha256(full.contiguous().numpy().tobytes()).hexdigest()!=self.source_sha256:raise ValueError("latency source mismatch")
        return c,decode_latency(full,self.n)
    def report(self):
        return dict(count=self.count.report(),latency_payload_bytes=len(self.payload)+12,payload_bytes=self.count.report()["packed_payload_bytes"]+len(self.payload)+12,original_float_bytes=self.shape[0]*self.shape[1]*8,digest_bytes=128)
