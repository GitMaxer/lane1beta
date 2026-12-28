"""Research-only lazy, version-bound drive-time borrower for CPU synapses.

Exclusive single-thread scope; no .data/raw-storage writes or inference tensors.
The caller must consume the returned buffer before another drive or clock.
"""
from __future__ import annotations
import math
import torch
from ziwago.core.synapse import GenesisSynapse, SPARSE_INPUT_THRESHOLD, _W_EFF_CACHE
from .compact_active_drive import compact_active_drive

def _stamp(t):
    return (id(t),t._version)

class ActiveDriveBorrow:
    def __init__(self,syn,compact=None,*,native_drive=None):
        if syn.enable_block_sparse or syn.enable_het_syn or syn.w_slow.device.type!="cpu" or syn.w_slow.dtype!=torch.float32 or compact is not None and compact.syn is not syn:
            raise ValueError("unsupported lazy borrower")
        self.syn=syn;self.compact=compact;self.native_drive=native_drive or GenesisSynapse.drive;self.receipt=None;self.cache_stamp=None
        self.closed=False;self.drives=self.sparse=self.full=self.borrows=self.materializations=0
    def _token(self):
        s=self.syn
        if self.closed or s.enable_block_sparse or s.enable_het_syn or not math.isfinite(float(s.stp_gain)):
            raise ValueError("stale lazy borrower")
        common=(_stamp(s.mask),_stamp(s.w_slow),_stamp(s.w_fast),float(s.stp_gain))
        if self.compact is None:return common+(_stamp(s.u_syn),)
        self.compact._guard();p=self.compact.state
        return common+(id(p),_stamp(p.active),_stamp(p.inactive),_stamp(p.indices),_stamp(p.values))
    def invalidate(self):
        self.receipt=None;self.cache_stamp=None
    @torch.no_grad()
    def drive(self,x,apical_subspace_hint=None,*,return_transmission_gate=False):
        self.invalidate();self._token();s=self.syn;s._validate_drive_input(x)
        if x.dtype!=torch.float32 or x.device.type!="cpu":raise ValueError("unsupported lazy input")
        n=s.n_pre
        if x.ndim==2 and n>=32:
            active=(x.abs()>SPARSE_INPUT_THRESHOLD).any(0);count=int(active.sum())
        else:count=n
        if x.ndim!=2 or n<32 or count>=int(.35*n):
            out=self.native_drive(s,x);self.full+=1
            self.cache_stamp=_stamp(_W_EFF_CACHE[s])
        elif self.compact is not None:
            out,_=compact_active_drive(self.compact,x);self.sparse+=1
        else:
            if count:
                idx=active.nonzero().flatten();a=x.index_select(1,idx)
                a=torch.where(a.abs()>SPARSE_INPUT_THRESHOLD,a,torch.zeros_like(a))
                w=s.w_slow.index_select(1,idx).add_(s.w_fast.index_select(1,idx)).mul_(s.mask.index_select(1,idx)).mul_(s.u_syn.index_select(1,idx)).mul_(s.stp_gain)
                out=a@w.T
            else:out=torch.zeros(x.shape[0],s.n_post,dtype=x.dtype)
            self.sparse+=1
        self.receipt=self._token();self.drives+=1
        return (out,None) if return_transmission_gate else out
    @torch.no_grad()
    def borrow(self):
        if self.receipt is None or self.receipt!=self._token():raise RuntimeError("Missing or stale drive-time weight receipt")
        s=self.syn;buf=_W_EFF_CACHE.get(s)
        if self.cache_stamp is None:
            buf=s._effective_weight();self.cache_stamp=_stamp(buf);self.materializations+=1
        elif buf is None or self.cache_stamp!=_stamp(buf):raise RuntimeError("Modified drive-time weight buffer")
        self.borrows+=1
        return buf.detach()
    def advance(self,*args,**kwargs):
        self.invalidate()
        if self.compact is None:return self.syn.advance_time(*args,**kwargs)
        return self.compact.advance(*args,**kwargs)
    def close(self):
        self.invalidate();self.closed=True
