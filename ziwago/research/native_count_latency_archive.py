"""Research-only exact count and first-latency feature archive."""
from __future__ import annotations
import torch
from .exact_count_replay import ExactCountReplay

def native_count_latency(spikes):
    if spikes.ndim!=2 or len(spikes)<1 or not torch.isfinite(spikes).all() or not bool(((spikes==0)|(spikes==1)).all()):raise ValueError("invalid native spikes")
    s=spikes.bool();n=len(s);count=s.sum(0).float()/n;first=s.to(torch.int64).argmax(0)
    # Zero means absent; n-index in [1,n] is a reversible positive time code.
    code=torch.where(s.any(0),n-first,torch.zeros_like(first)).float()/n
    return count,code

def decode_latency(code,n,tau=20.):
    if code.ndim<1 or type(n) is not int or n<1 or not 0<tau or not torch.isfinite(code).all():raise ValueError("invalid latency code")
    q=(code.double()*n).round()
    if bool(((q<0)|(q>n)).any()) or not torch.equal(q.float()/n,code):raise ValueError("noninteger native latency code")
    return torch.where(q>0,torch.exp(-(n-q.float())/tau),torch.zeros_like(code))

class NativeCountLatencyArchive:
    def __init__(self,counts,codes,n):
        if counts.shape!=codes.shape:raise ValueError("count/latency shape mismatch")
        if not torch.equal(counts>0,codes>0):raise ValueError("inconsistent native presence")
        self.count=ExactCountReplay(counts,n);self.latency=ExactCountReplay(codes,n);self.n=n
    def restore(self):
        c=self.count.restore(self.count.source_sha256,self.count.archive_sha256)
        l=self.latency.restore(self.latency.source_sha256,self.latency.archive_sha256)
        return c,decode_latency(l,self.n)
    def report(self):
        c=self.count.report();l=self.latency.report()
        return dict(count=c,latency=l,payload_bytes=c["packed_payload_bytes"]+l["packed_payload_bytes"],original_float_bytes=c["original_bytes"]+l["original_bytes"],digest_bytes=128)
