"""Research-only actual resource update substitution on isolated CPU synapse.

This is not a default runtime path. Dense native materialization remains
required by existing consumers and checkpoint contracts.
"""
from __future__ import annotations
import math
import torch
from .packed_resource_state import PackedResourceState

class LocalPackedResourceExecutor:
    def __init__(self,syn,*,direct_buffer=False):
        if syn.w_slow.device.type!="cpu" or syn.w_slow.dtype!=torch.float32 or not syn.externally_clocked or syn.learning_enabled or syn.enable_scaffold or syn.enable_het_syn or "_recover_resource" in vars(syn):raise ValueError("unsupported native synapse owner")
        self.syn=syn;self.direct_buffer=bool(direct_buffer);self.state=PackedResourceState(syn.u_syn,syn.mask);self.token=self._token()
    def _token(self):
        s=self.syn
        return (id(s.u_syn),s.u_syn._version,id(s.mask),s.mask._version)
    @torch.no_grad()
    def advance(self,dt,pre,post=None,*,spend=True,pre_active=None):
        s=self.syn
        if self._token()!=self.token or s.learning_enabled or not s.externally_clocked or s.enable_het_syn or s.enable_scaffold:raise ValueError("stale or unsupported native resource owner")
        if type(spend) is not bool or not math.isfinite(dt) or dt<=0 or not math.isfinite(float(s.glutamine_rate)) or pre.dtype!=torch.float32 or pre.shape!=(s.n_pre,) or pre.device.type!="cpu" or not torch.isfinite(pre).all():raise ValueError("invalid native resource input")
        if post is not None and (post.dtype!=torch.float32 or post.shape!=(s.n_post,) or post.device.type!="cpu" or not torch.isfinite(post).all()):raise ValueError("invalid native post input")
        x=pre.clone() if spend and pre_active is not False else torch.zeros_like(pre)
        # Native clock still updates traces. Recovery/spend are replaced only
        # on this isolated owner with no other resource consumers mid-tick.
        if "_recover_resource" in vars(s):raise ValueError("unexpected recovery override")
        s._recover_resource=lambda *a,**k:None
        try:s.advance_time(dt,s_pre=pre,s_post=post,decay_weights=False,plasticity_enabled=False,spend_resource=False,pre_active=pre_active)
        finally:delattr(s,"_recover_resource")
        count=self.state.step(x,dt,float(s.glutamine_rate),s.mask,verify_mask=False)
        if self.direct_buffer:
            # The exact owner/mask version token was checked before the native
            # immutable-mask clock; existing dense buffer is retained.
            torch.where(s.mask,self.state.active[None,:],self.state.inactive[None,:],out=s.u_syn)
            if len(self.state.indices):s.u_syn.flatten()[self.state.indices]=self.state.values
        else:s.u_syn.copy_(self.state.materialize(s.mask))
        self.token=self._token();return count
