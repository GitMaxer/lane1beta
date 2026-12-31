"""Conservative CPU basis memo; exact selected active anchor set only."""
from collections import OrderedDict
import time,statistics
import torch
from credit import MODES,req,direction as reference

class BasisMemo:
    def __init__(self,cap=8):
        req(type(cap)is int and 1<=cap<=32,"bounded basis cache")
        self.cap=cap;self.entries=OrderedDict();self.hit=0;self.miss=0;self.content_reject=0
    def basis(self,anchors,x):
        if not anchors:return x.new_zeros((0,len(x)))
        key=tuple((id(a),a._version,tuple(a.shape),str(a.dtype),str(a.device))for a in anchors)
        if key in self.entries:
            old,basis=self.entries[key]
            if all(torch.equal(a,b)for a,b in zip(anchors,old)):
                self.hit+=1;self.entries.move_to_end(key);return basis
            self.content_reject+=1;del self.entries[key]
        self.miss+=1
        a=torch.stack(anchors).double();_,s,v=torch.linalg.svd(a,full_matrices=False)
        basis=v[s>1e-5]
        self.entries[key]=(tuple(z.detach().clone()for z in anchors),basis)
        while len(self.entries)>self.cap:self.entries.popitem(last=False)
        return basis
    def direction(self,x,anchors,mode):
        req(mode in MODES and x.ndim==1 and x.dtype==torch.float32 and bool(torch.isfinite(x).all()) and float(x.norm())>0,"valid actual read")
        if anchors:
            basis=self.basis(anchors,x)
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
        return dict(calls=len(self.records),exact=sum(r["exact"]for r in self.records),hits=self.memo.hit,misses=self.memo.miss,content_reject=self.memo.content_reject,geometry_hits=pair(hit),geometry_cold=pair(cold),entry_cap=self.memo.cap,retained=len(self.memo.entries))
