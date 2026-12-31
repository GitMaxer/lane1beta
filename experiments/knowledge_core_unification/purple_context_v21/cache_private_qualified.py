"""P21 qualified private basis memo; original evidence/source unchanged.

Source parent 5ed8694bdc3a547d0cf689189195870981057c2f.
Only private synchronous CPU FP32 contiguous actual anchor subsets cached.
Public basis() returns an owned clone, never a borrowed cache tensor.
Unsupported inputs bypass cache to the original exact reference.
"""
from collections import OrderedDict
import time,statistics,threading
import torch
from credit import MODES,req,direction as reference

class BasisMemo:
    def __init__(self,cap=8):
        req(type(cap)is int and 1<=cap<=32,"bounded basis cache")
        self.cap=cap;self._entries=OrderedDict();self.hit=0;self.miss=0;self.content_reject=0
        self.bypass=0;self._tid=threading.get_ident()
    @property
    def retained(self):return len(self._entries)
    def _thread(self):req(threading.get_ident()==self._tid,"foreign basis memo thread")
    @staticmethod
    def _reference_basis(anchors,x):
        if not anchors:return x.new_zeros((0,len(x)))
        a=torch.stack(anchors).double();_,s,v=torch.linalg.svd(a,full_matrices=False)
        return v[s>1e-5]
    @staticmethod
    def _qualified(anchors,x):
        if type(x)is not torch.Tensor or x.device.type!="cpu" or x.dtype!=torch.float32:
            return False
        for a in anchors:
            if (type(a)is not torch.Tensor or a.device.type!="cpu" or a.dtype!=torch.float32
                or a.shape!=x.shape or a.layout!=torch.strided or not a.is_contiguous()
                or a.requires_grad):
                return False
            try:_=a._version
            except RuntimeError:return False
        return True
    @staticmethod
    def _same_bytes(a,b):
        # Actual eligible tensors are contiguous CPU float32. Compare bit
        # patterns rather than numeric equality (signed zero included).
        return bool(torch.equal(a.detach().view(torch.uint8),b.view(torch.uint8)))
    def _basis(self,anchors,x):
        self._thread()
        if not anchors:return x.new_zeros((0,len(x)))
        if not self._qualified(anchors,x):
            self.bypass+=1
            return self._reference_basis(anchors,x)
        key=tuple((id(a),a._version,tuple(a.shape),str(a.dtype),str(a.device))for a in anchors)
        if key in self._entries:
            old,basis=self._entries[key]
            if all(self._same_bytes(a,b)for a,b in zip(anchors,old)):
                self.hit+=1;self._entries.move_to_end(key);return basis
            self.content_reject+=1;del self._entries[key]
        self.miss+=1
        basis=self._reference_basis(anchors,x)
        self._entries[key]=(tuple(z.detach().clone()for z in anchors),basis)
        while len(self._entries)>self.cap:self._entries.popitem(last=False)
        return basis
    def basis(self,anchors,x):
        # Diagnostic readback explicitly returns a copy. Internal direction is
        # the only no-copy borrower; it uses nonmutating matrix operations.
        return self._basis(anchors,x).clone()
    def direction(self,x,anchors,mode):
        self._thread()
        req(mode in MODES and x.ndim==1 and x.dtype==torch.float32 and bool(torch.isfinite(x).all()) and float(x.norm())>0,"valid actual read")
        if anchors:
            basis=self._basis(anchors,x)
            z=(x.double()-basis.T@(basis@x.double())).to(x)
        else:basis=x.new_zeros((0,len(x)));z=x
        rr=float(z.norm()/x.norm());req(0<=rr<=1.00001,"residual ratio")
        d=min(1.,rr);scale=1. if d<=1e-8 else min(3.,1/(d*d),1.5/d)
        y=x if mode=="stock" else z*scale if mode=="hard" else x*float(z.norm()*scale/x.norm())
        req(bool(torch.isfinite(y).all()) and float(y.norm()/x.norm())<=1.500003,"bounded actual credit norm")
        return y,dict(rank=int(len(basis)),ratio=rr,scale=scale,norm_ratio=float(y.norm()/x.norm()),leverage=float(x@y)/float(x@x))

class VerifyMemo:
    def __init__(self):self.memo=BasisMemo();self.records=[];self.n=0
    def __call__(self,x,anchors,mode):
        # Alternating order, matched actual teacher read/anchor tensors.
        self.n+=1;h=self.memo.hit
        def call(fn):
            t=time.perf_counter_ns();z=fn(x,anchors,mode);return z,time.perf_counter_ns()-t
        if self.n%2:
            (a,ra),ta=call(reference);(b,rb),tb=call(self.memo.direction)
        else:
            (b,rb),tb=call(self.memo.direction);(a,ra),ta=call(reference)
        req(torch.equal(a,b) and ra==rb,"actual exact cached geometry mismatch")
        self.records.append(dict(anchors=len(anchors),rank=ra["rank"],hit=self.memo.hit>h,ref_ns=ta,cache_ns=tb,exact=True))
        return b,rb
    def summary(self):
        hit=[r for r in self.records if r["hit"]]
        cold=[r for r in self.records if r["anchors"]and not r["hit"]]
        def pair(rows):
            return dict(n=len(rows),median_ref_ns=statistics.median(r["ref_ns"]for r in rows)if rows else None,median_cache_ns=statistics.median(r["cache_ns"]for r in rows)if rows else None,ref_total_ns=sum(r["ref_ns"]for r in rows),cache_total_ns=sum(r["cache_ns"]for r in rows))
        return dict(calls=len(self.records),exact=sum(r["exact"]for r in self.records),hits=self.memo.hit,misses=self.memo.miss,content_reject=self.memo.content_reject,geometry_hits=pair(hit),geometry_cold=pair(cold),entry_cap=self.memo.cap,retained=self.memo.retained,bypass=self.memo.bypass)
