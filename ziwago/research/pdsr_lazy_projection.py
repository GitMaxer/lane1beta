"""Research-only lazy effective slices at native CPU PDSR projection seam.

The existing PDSR routine still owns input filtering, per-sample gates,
diagnostics, accumulation and heap. Only index_select/t are supplied by the
transient lazy view. Neither the view nor the borrow enters runtime state.
"""
from __future__ import annotations
import math
import torch
from ziwago.core.synapse import _W_EFF_CACHE

def stamp(s):
    if s.w_slow.device.type!="cpu" or s.w_slow.dtype!=torch.float32 or not math.isfinite(float(s.stp_gain)):
        raise ValueError("unsupported PDSR resource")
    return tuple((id(x),x._version) for x in (s.w_slow,s.w_fast,s.mask,s.u_syn))+(float(s.stp_gain),)

class _View:
    def __init__(self,owner,rows=None,cols=None):
        self.owner=owner;self.rows=rows;self.cols=cols
    def index_select(self,dim,idx):
        if dim not in (0,1) or idx.ndim!=1 or idx.dtype!=torch.int64:raise ValueError("unsupported PDSR slice")
        if dim==0:
            rows=idx if self.rows is None else self.rows.index_select(0,idx)
            return _View(self.owner,rows,self.cols)
        cols=idx if self.cols is None else self.cols.index_select(0,idx)
        return _View(self.owner,self.rows,cols)
    def t(self):
        return self.owner.materialize(self.rows,self.cols).t()

class PDSRLazyProjection:
    def __init__(self,syn):
        if not syn.enable_block_sparse or "_effective_weight" in vars(syn):raise ValueError("unsupported PDSR owner")
        self.syn=syn;stamp(syn);self.receipt=None;self.cache=None;self.opened=False
        self.drives=self.projections=self.positions=self.full_positions=self.borrows=self.materializations=self.silent_refusals=0
        self.contact_borrows=self.contact_rows=self.contact_materialized_positions=0
    def invalidate(self):
        self.receipt=None;self.cache=None;self.opened=False
    def _guard(self):
        if self.receipt is None or self.receipt!=stamp(self.syn):raise RuntimeError("stale PDSR effective receipt")
    @torch.no_grad()
    def materialize(self,rows,cols):
        self._guard();s=self.syn
        self.projections+=1;self.positions+=(s.n_post if rows is None else len(rows))*(s.n_pre if cols is None else len(cols));self.full_positions+=s.n_post*s.n_pre
        if rows is None and cols is None:
            v=self._native_effective();self.cache=(id(v),v._version);return v
        def select(t):
            if rows is not None:t=t.index_select(0,rows)
            if cols is not None:t=t.index_select(1,cols)
            return t
        return select(s.w_slow).clone().add_(select(s.w_fast)).mul_(select(s.mask)).mul_(select(s.u_syn)).mul_(s.stp_gain)
    @torch.no_grad()
    def drive(self,x,apical_subspace_hint=None,*,return_transmission_gate=False):
        self.invalidate();s=self.syn
        if not s.enable_block_sparse or x.dtype!=torch.float32 or x.device.type!="cpu" or "_effective_weight" in vars(s):raise ValueError("unsupported native PDSR drive")
        self.receipt=stamp(s);self._native_effective=s._effective_weight
        def effective():
            self.opened=True
            return _View(self)
        s._effective_weight=effective
        try:
            v=s.drive_pdsr(x,apical_subspace_hint=apical_subspace_hint,return_transmission_gate=return_transmission_gate)
            self._guard();self.drives+=1
            return v
        except BaseException:
            self.invalidate();raise
        finally:delattr(s,"_effective_weight")
    @torch.no_grad()
    def borrow(self):
        self._guard()
        if not self.opened:
            self.silent_refusals+=1;raise RuntimeError("Missing drive-time weight buffer on silent PDSR projection")
        if self.cache is None:
            v=self._native_effective();self.cache=(id(v),v._version);self.materializations+=1
        else:
            v=_W_EFF_CACHE.get(self.syn)
            if v is None or self.cache!=(id(v),v._version):raise RuntimeError("stale PDSR cache")
        self.borrows+=1
        return v.detach()

class ContactRowsView:
    """Explicit contact-only view, not the native full Tensor borrow API."""
    def __init__(self,owner):
        self.owner=owner;self.shape=(owner.syn.n_post,owner.syn.n_pre);self.device=owner.syn.w_slow.device
    def is_floating_point(self):return True
    @torch.no_grad()
    def index_select(self,dim,idx):
        if dim!=0 or idx.ndim!=1 or idx.dtype!=torch.int64:raise ValueError("contact-only row read")
        o=self.owner;o._guard();s=o.syn;o.contact_rows+=len(idx)
        if o.cache is not None:
            v=_W_EFF_CACHE.get(s)
            if v is None or o.cache!=(id(v),v._version):raise RuntimeError("stale PDSR cache")
            return v.index_select(0,idx)
        o.contact_materialized_positions+=len(idx)*s.n_pre
        def get(t):return t.index_select(0,idx)
        return get(s.w_slow).add_(get(s.w_fast)).mul_(get(s.mask)).mul_(get(s.u_syn)).mul_(s.stp_gain)

def contact_view(owner):
    """Call only for cell-contact provenance, never voltage trace/full borrower."""
    owner._guard()
    if not owner.opened:
        owner.silent_refusals+=1;raise RuntimeError("Missing drive-time weight buffer on silent PDSR projection")
    owner.contact_borrows+=1
    return ContactRowsView(owner)
