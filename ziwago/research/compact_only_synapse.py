"""Research-only isolated compact resource owner with native clock and drive."""
from __future__ import annotations
import math
import torch
from .packed_resource_state import PackedResourceState
from .packed_effective_buffer import effective_into
from ziwago.core.synapse import _W_EFF_CACHE

class CompactOnlySynapse:
    """Remove dense u_syn while inside strict isolated nonlearning scope.

    Native ordinary drive & advance_time still execute, only resource clock
    and effective representation are substituted. Unsupported operations
    (morphology, export, plasticity) must stay outside the scope.
    """
    def __init__(self,syn,*,reuse_state=None):
        if syn.w_slow.device.type!="cpu" or syn.w_slow.dtype!=torch.float32 or not syn.externally_clocked or syn.learning_enabled or syn.enable_scaffold or syn.enable_het_syn or syn.enable_block_sparse or any(k in vars(syn) for k in ("_recover_resource","_effective_weight")):raise ValueError("unsupported compact-only owner")
        self.syn=syn
        if reuse_state is None:self.state=PackedResourceState(syn.u_syn,syn.mask)
        else:
            if not isinstance(reuse_state,PackedResourceState) or not torch.equal(reuse_state.materialize(syn.mask).view(torch.int32),syn.u_syn.view(torch.int32)):raise ValueError("unbound compact state reuse")
            self.state=reuse_state
        self.mask_token=(id(syn.mask),syn.mask._version);self.closed=False
        delattr(syn,"u_syn")
        syn._recover_resource=lambda *a,**kw:None
        syn._effective_weight=self._effective
    def _guard(self):
        s=self.syn
        if self.closed or hasattr(s,"u_syn") or (id(s.mask),s.mask._version)!=self.mask_token or s.learning_enabled or not s.externally_clocked or s.enable_het_syn or s.enable_scaffold or s.enable_block_sparse:raise ValueError("stale or unsupported compact-only owner")
    @torch.no_grad()
    def _effective(self):
        self._guard();s=self.syn;buf=_W_EFF_CACHE.get(s)
        if buf is None or buf.shape!=s.w_slow.shape or buf.dtype!=s.w_slow.dtype:buf=torch.empty_like(s.w_slow);_W_EFF_CACHE[s]=buf
        return effective_into(self.state,buf,s.w_slow,s.w_fast,s.mask,s.stp_gain,verify_mask=False)
    @torch.no_grad()
    def advance(self,dt,pre,post=None,*,spend=True,pre_active=None):
        self._guard();s=self.syn
        if type(spend) is not bool or not math.isfinite(dt) or dt<=0 or not math.isfinite(float(s.glutamine_rate)) or pre.dtype!=torch.float32 or pre.shape!=(s.n_pre,) or pre.device.type!="cpu" or not torch.isfinite(pre).all():raise ValueError("invalid native resource input")
        if post is not None and (post.dtype!=torch.float32 or post.shape!=(s.n_post,) or post.device.type!="cpu" or not torch.isfinite(post).all()):raise ValueError("invalid post")
        x=pre.clone() if spend and pre_active is not False else torch.zeros_like(pre)
        s.advance_time(dt,s_pre=pre,s_post=post,decay_weights=False,plasticity_enabled=False,spend_resource=False,pre_active=pre_active)
        return self.state.step(x,dt,float(s.glutamine_rate),s.mask,verify_mask=False)
    def audit_resource(self):
        self._guard();return self.state.materialize(self.syn.mask)
    def close(self):
        self._guard();s=self.syn;s.u_syn=self.state.materialize(s.mask);delattr(s,"_recover_resource");delattr(s,"_effective_weight");self.closed=True
